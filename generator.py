"""Modly model lifecycle adapter for the pinned HairDeck image pipeline."""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import io
import logging
from pathlib import Path
import shutil
import tempfile
import threading
import uuid

from services.generators.base import BaseGenerator, GenerationCancelled

from hairdeck_runtime import (
    CancelPipeline,
    finalize_metadata,
    missing_weights,
    observe_pipeline,
    parse_params,
    prepare_sources,
    require_weights,
    runtime_environment,
    validate_glb,
)


log = logging.getLogger(__name__)


class HairDeckGenerator(BaseGenerator):
    MODEL_ID = "hairdeck"
    MODEL_NODE_ID = "image-to-hair"
    DISPLAY_NAME = "HairDeck"
    VRAM_GB = 12  # Recommended headroom; upstream also reports an 8 GB offload run.

    def __init__(self, model_dir: Path, outputs_dir: Path) -> None:
        super().__init__(Path(model_dir), Path(outputs_dir))
        self._lock = threading.RLock()

    def is_downloaded(self) -> bool:
        return not missing_weights(Path(self.model_dir))

    def load(self) -> None:
        with self._lock:
            if self.is_loaded():
                return
            require_weights(Path(self.model_dir))
            prepare_sources()
            with runtime_environment(self.model_dir, self.outputs_dir):
                self._load_pipeline()

    def _load_pipeline(self) -> None:
        # All heavy imports stay out of registry/module discovery.
        import torch

        if not torch.cuda.is_available() or torch.version.hip is not None:
            raise RuntimeError(
                "This HairDeck extension requires an NVIDIA CUDA GPU. "
                "Check the NVIDIA driver and run Repair for this extension."
            )
        if torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "HairDeck's released pipeline requires bfloat16 on an Ampere-or-newer NVIDIA GPU "
                "(compute capability 8.0+). RTX 20-series GPUs are not supported by this adapter."
            )
        try:
            from hairdeck.infer.image import Pipeline

            pipeline = Pipeline(device="cuda", offload="auto", colors=True, chains=True,
                                out_root=str(Path(self.outputs_dir).resolve()))
            problems = []
            if pipeline.color is None:
                problems.append(f"color model: {pipeline.color_error}")
            if pipeline.chain is None:
                problems.append(f"chain model: {pipeline.chain_error}")
            if problems:
                del pipeline
                raise RuntimeError("HairDeck could not load required components: " + "; ".join(problems))
            self._model = pipeline
        except Exception:
            self._model = None
            gc.collect()
            torch.cuda.empty_cache()
            raise

    def generate(self, image_bytes: bytes, params: dict, progress_cb=None, cancel_event=None) -> Path:
        with self._lock:
            self._check_cancelled(cancel_event)
            if params is None:
                params = {}
            if not isinstance(params, dict):
                raise ValueError("HairDeck parameters must be an object.")
            options = parse_params({
                "seed": params.get("seed", 0),
                "steps": params.get("steps", 50),
                "guidance": params.get("guidance", 2.0),
                "colors": params.get("colors", "true"),
                "chains": params.get("chains", "true"),
                "include_head": params.get("include_head", "false"),
            })
            image = self._decode_image(image_bytes)
            staging = None
            try:
                self._report(progress_cb, 1, "Checking HairDeck models")
                self.load()
                self._check_cancelled(cancel_event)
                output_root = Path(self.outputs_dir).resolve()
                output_root.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                final = output_root / f"hairdeck_{stamp}_{options['seed']}_{uuid.uuid4().hex[:8]}"
                staging = Path(tempfile.mkdtemp(prefix=".hairdeck-", dir=output_root))
                with runtime_environment(self.model_dir, output_root):
                    with observe_pipeline(self._model, progress_cb, cancel_event):
                        result = self._model.run(
                            image,
                            seed=options["seed"], steps=options["steps"], cfg=options["guidance"],
                            n_samples=1, out_dir=str(staging), write=True,
                            colors=options["colors"], chains=options["chains"], batch_variations=False,
                        )
                self._check_cancelled(cancel_event)
                sample = self._require_result(result, options, staging)
                for note in result.get("notes", []):
                    log.info("HairDeck: %s", note)
                self._report(progress_cb, 94, "Validating the hair mesh, UVs, and colors")
                selected = sample["glb" if options["include_head"] else "glb_nohead"]
                source = Path(selected).resolve()
                source.relative_to(staging.resolve())
                artifact = staging / "hair.glb"
                shutil.copyfile(source, artifact)
                stats = validate_glb(artifact)
                finalize_metadata(staging, final, options, stats)
                self._check_cancelled(cancel_event)
                staging.rename(final)
                self._report(progress_cb, 100, "HairDeck hair cards ready")
                return final / "hair.glb"
            except CancelPipeline:
                self.unload()
                raise GenerationCancelled() from None
            except GenerationCancelled:
                self.unload()
                raise
            except Exception:
                # The host can reload after a failed stage; retain no half-loaded
                # pipelines or potentially invalid CUDA state.
                self.unload()
                raise
            finally:
                if staging is not None and staging.exists():
                    shutil.rmtree(staging)
                image.close()

    @staticmethod
    def _decode_image(image_bytes):
        from PIL import Image, ImageOps, UnidentifiedImageError

        if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
            raise ValueError("HairDeck needs a nonempty character image.")
        try:
            with Image.open(io.BytesIO(image_bytes)) as original:
                original.load()
                image = ImageOps.exif_transpose(original)
                alpha = image.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in image.info
                return image.convert("RGBA" if alpha else "RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError("HairDeck could not decode the input image. Use a valid PNG, JPEG, or WebP.") from exc

    @staticmethod
    def _require_result(result, options, staging):
        if not result.get("ok") or not result.get("samples"):
            raise RuntimeError(result.get("message") or "HairDeck generated no hair cards. Try another image or seed.")
        sample = result["samples"][0]
        if options["colors"] and not sample.get("colors"):
            raise RuntimeError("HairDeck's color stage failed: " + "; ".join(result.get("notes", [])))
        if options["chains"]:
            chain_file = sample.get("chains_json")
            if chain_file is None or sample.get("n_chains") is None:
                raise RuntimeError("HairDeck's chain stage failed: " + "; ".join(result.get("notes", [])))
            chain_path = Path(chain_file).resolve()
            chain_path.relative_to(staging.resolve())
            if not chain_path.is_file() or chain_path.stat().st_size == 0:
                raise RuntimeError("HairDeck did not write the spring-chain data.")
        selected = sample.get("glb" if options["include_head"] else "glb_nohead")
        if not selected or sample.get("n_meshed", 0) <= 0:
            raise RuntimeError("HairDeck produced no usable hair mesh. Try a different image or seed.")
        return sample

    def unload(self) -> None:
        with self._lock:
            pipeline, self._model = self._model, None
            if pipeline is not None:
                try:
                    pipeline.clear_image_cache()
                    pipeline.residency.release()
                except Exception as exc:
                    # State is already marked unloaded, even after a CUDA error.
                    log.warning("HairDeck cleanup: %s", exc)
                del pipeline
            super().unload()
