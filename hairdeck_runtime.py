"""Small, dependency-light helpers for Modly's HairDeck adapter."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import json
import math
import os
from pathlib import Path
import platform
import secrets
import struct
import sys


EXTENSION_DIR = Path(__file__).resolve().parent
UPSTREAM_REVISION = "2f954d5cc13185709af45dfa0940d4b9310b838c"
HOST_REVISION = "2adc5fce1be39d7b06dac5e606df5d43ea8334eb"
DEFAULTS = {
    "seed": 0,
    "steps": 50,
    "guidance": 2.0,
    "colors": "true",
    "chains": "true",
    "include_head": "false",
}


def accelerator_info(torch, expected=None, *, require_device=True) -> dict:
    """Describe the installed backend; require a usable GPU for real inference.

    ROCm deliberately uses torch.cuda APIs. Only NVIDIA is checked against an
    NVIDIA compute capability. CPU is available solely for installation/CI
    diagnostics and never selected as an inference fallback.
    """
    if expected not in (None, "cuda", "rocm", "mps", "cpu"):
        raise ValueError(f"Unknown accelerator: {expected!r}")
    hip = getattr(torch.version, "hip", None)
    cuda = getattr(torch.version, "cuda", None)
    if hip:
        backend, device = "rocm", "cuda"
    elif cuda:
        backend, device = "cuda", "cuda"
    elif sys.platform == "darwin" and torch.backends.mps.is_built():
        backend, device = "mps", "mps"
    else:
        backend, device = "cpu", "cpu"
    if expected is not None and backend != expected:
        raise RuntimeError(
            f"HairDeck expected the {expected} backend but this PyTorch build provides {backend}. "
            "Run Repair in Modly > Models to install the matching runtime."
        )
    available = (torch.cuda.is_available() if device == "cuda" else
                 torch.backends.mps.is_available() if device == "mps" else False)
    if require_device:
        if backend == "cpu":
            raise RuntimeError(
                "HairDeck requires NVIDIA CUDA, AMD ROCm on Linux x64, or Apple Silicon MPS. "
                "CPU inference is not enabled. Run Repair in Modly > Models."
            )
        if backend == "rocm":
            if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
                raise RuntimeError("HairDeck's ROCm runtime requires Linux x64.")
            if not available:
                raise RuntimeError(
                    "ROCm cannot access an AMD GPU. Check the ROCm-compatible amdgpu driver "
                    "and access to /dev/kfd and /dev/dri, then run Repair."
                )
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("HairDeck requires BF16 support on the selected AMD GPU.")
        elif backend == "cuda":
            if not available:
                raise RuntimeError("CUDA initialization failed. Check the NVIDIA driver and run Repair.")
            if torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "HairDeck requires native BF16 on NVIDIA Ampere or newer (SM 80+). "
                    "RTX 20-series GPUs are not supported."
                )
        elif backend == "mps":
            if platform.machine().lower() not in ("arm64", "aarch64"):
                raise RuntimeError("HairDeck's MPS runtime requires native Apple Silicon Python, not Intel/Rosetta.")
            if not torch.backends.mps.is_macos_or_newer(14, 0):
                raise RuntimeError("HairDeck requires macOS 14 or newer for BF16 on Apple MPS.")
            if not available:
                raise RuntimeError("Apple MPS is unavailable. Check the macOS version and run Repair with native ARM64 Python.")
    gpu = torch.cuda.get_device_name(0) if available and device == "cuda" else "Apple MPS" if available else None
    gfx = None
    if backend == "rocm" and available:
        raw = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        gfx = raw.split(":", 1)[0].lower() or None
    return {"backend": backend, "device": device, "offload": "auto" if device == "cuda" else "off",
            "gpu": gpu, "gfx_target": gfx, "cuda_runtime": cuda, "rocm_runtime": hip}


def release_accelerator_cache(torch) -> None:
    """Release the active GPU allocator after a failed pipeline construction."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


class CancelPipeline(BaseException):
    """Bypass upstream's optional-stage Exception fallbacks on cancellation."""


def manifest() -> dict:
    with (EXTENSION_DIR / "manifest.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def required_files(model_dir: Path):
    """Resolve exactly the checks consumed by Modly's multi-source downloader."""
    for source in manifest()["nodes"][0]["model_sources"]:
        for check in source["checks"]:
            relative = Path(source["destination"]) / check
            yield relative, model_dir / relative


def missing_weights(model_dir: Path) -> list[str]:
    missing = []
    root = Path(model_dir).resolve()
    for relative, path in required_files(root):
        try:
            valid = path.is_file() and path.stat().st_size > 0
            current = root
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    valid = False
            if not valid:
                missing.append(relative.as_posix())
        except OSError:
            missing.append(relative.as_posix())
    return missing


def require_weights(model_dir: Path) -> None:
    missing = missing_weights(model_dir)
    if missing:
        detail = ", ".join(missing[:5])
        if len(missing) > 5:
            detail += f" (and {len(missing) - 5} more)"
        raise RuntimeError(
            "HairDeck model files are missing, empty, or incomplete: " + detail + ". "
            "Open Modly > Models > HairDeck and download the weights. "
            "Accept the official SAM 3 and DINOv3 licenses and configure your Hugging Face "
            "read token in Settings > Integrations first. Setup/Repair installs dependencies only."
        )


def _integer(value, name: str, low: int, high: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer between {low} and {high}.")
    try:
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError
        result = int(number)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer between {low} and {high}.") from exc
    if not low <= result <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return result


def _boolean(value, name: str) -> bool:
    value = str(value).strip().lower()
    if value in {"true", "1", "on", "yes"}:
        return True
    if value in {"false", "0", "off", "no"}:
        return False
    raise ValueError(f"{name} must be true or false.")


def parse_params(params: dict | None) -> dict:
    if params is not None and not isinstance(params, dict):
        raise ValueError("HairDeck parameters must be an object.")
    values = DEFAULTS | (params or {})
    seed = _integer(values["seed"], "Seed", -1, 2147483647)
    steps = _integer(values["steps"], "Sampling steps", 1, 100)
    try:
        guidance = float(values["guidance"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Guidance strength must be a finite number between 0 and 10.") from exc
    if isinstance(values["guidance"], bool) or not math.isfinite(guidance) or not 0 <= guidance <= 10:
        raise ValueError("Guidance strength must be a finite number between 0 and 10.")
    return {
        "seed": secrets.randbelow(2147483648) if seed == -1 else seed,
        "steps": steps,
        "guidance": guidance,
        **{key: _boolean(values[key], key) for key in ("colors", "chains", "include_head")},
    }


def prepare_sources() -> None:
    vendor = EXTENSION_DIR / "vendor"
    checks = {
        "hairdeck": "hairdeck/infer/image.py",
        "sam3": "sam3/model_builder.py",
        "dinov3": "hubconf.py",
    }
    for name, check in checks.items():
        if not (vendor / name / check).is_file():
            raise RuntimeError(f"HairDeck runtime source '{name}' is missing. Run Repair in Modly > Models.")
    # The model runs in its own Modly worker. Prefer the pinned sources even if
    # another package happens to be installed in this extension's venv.
    for name in ("sam3", "hairdeck"):
        source = str(vendor / name)
        if source not in sys.path:
            sys.path.insert(0, source)
        loaded = sys.modules.get(name)
        if loaded is not None and getattr(loaded, "__file__", None):
            if not Path(loaded.__file__).resolve().is_relative_to(vendor / name):
                raise RuntimeError(f"A different {name} source is already loaded. Restart HairDeck's model worker.")
    if sys.platform == "darwin":
        # Use the pinned upstream shim before SAM 3's unconditional Triton
        # imports. Its GPU kernels are never selected on the MPS path.
        from hairdeck.prep.sam3_ground import _triton_stub
        _triton_stub()


@contextmanager
def runtime_environment(model_dir: Path, outputs_dir: Path, *, device=None):
    """Every weight path stays under the UI-managed node directory."""
    root = Path(model_dir).resolve()
    cache = EXTENSION_DIR / ".cache"
    device = device or ("mps" if sys.platform == "darwin" else "cuda")
    if device not in ("cuda", "mps"):
        raise ValueError("HairDeck inference requires the cuda (NVIDIA/AMD) or mps device.")
    values = {
        "HAIRDECK_ROOT": str(root),
        "HAIRDECK_DATA": str(root / "data"),
        "HAIRDECK_CKPT": str(root / "ckpt"),
        "HAIRDECK_WEIGHTS": str(root / "third_party" / "weights"),
        "HAIRDECK_DINOV3_REPO": str(EXTENSION_DIR / "vendor" / "dinov3"),
        "HAIRDECK_SAM3_REPO": str(EXTENSION_DIR / "vendor" / "sam3"),
        "HAIRDECK_RESULTS": str(Path(outputs_dir).resolve()),
        "HAIRDECK_SCRATCH": str(cache / "scratch"),
        "HAIRDECK_LOGS": str(cache / "logs"),
        "HAIRDECK_DEVICE": device,
        "HAIRDECK_OFFLOAD": "off" if device == "mps" else "auto",
        "HAIRDECK_FAST": "0",
        "HAIRDECK_COMPILE": "0",
        "HAIRDECK_GRAPHS": "0",
        "HAIRDECK_IMAGE_CACHE": "0",
        "HAIRDECK_BATCH_VARIATIONS": "0",
        "HF_HOME": str(cache / "huggingface"),
        "TORCH_HOME": str(cache / "torch"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    old = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def observe_pipeline(pipeline, progress_cb, cancel_event):
    """Observe real upstream stages without copying its inference algorithm."""
    stages = {
        "prep": (10, "Segmenting the character, hair, and face"),
        "color_context": (30, "Encoding image color context"),
        "sample": (40, "Generating and decoding hair cards"),
        "card_colors": (76, "Predicting colors along each card"),
        "chains": (85, "Generating spring-chain data"),
    }
    originals = {}
    last_progress = -1

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise CancelPipeline()

    def wrap(original, pct, label):
        @wraps(original)
        def call(*args, **kwargs):
            nonlocal last_progress
            check_cancel()
            if progress_cb and pct >= last_progress:
                progress_cb(pct, label)
                last_progress = pct
            result = original(*args, **kwargs)
            check_cancel()
            return result
        return call

    try:
        for name, (pct, label) in stages.items():
            originals[name] = (name in pipeline.__dict__, getattr(pipeline, name))
            setattr(pipeline, name, wrap(originals[name][1], pct, label))
        check_cancel()
        yield
        check_cancel()
    finally:
        for name, (was_instance_attribute, original) in originals.items():
            if was_instance_attribute:
                setattr(pipeline, name, original)
            else:
                delattr(pipeline, name)


def validate_glb(path: Path) -> dict:
    """Check container bounds and the real UV/color-bearing triangle mesh."""
    import numpy as np
    import trimesh

    size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(20)
        if len(header) != 20:
            raise RuntimeError("HairDeck exported a truncated GLB header.")
        magic, version, declared, json_size, chunk_type = struct.unpack("<4sIIII", header)
        if magic != b"glTF" or version != 2 or declared != size or chunk_type != 0x4E4F534A:
            raise RuntimeError("HairDeck exported an invalid GLB 2.0 container.")
        if json_size > size - 20 or json_size > 16 * 1024 * 1024:
            raise RuntimeError("HairDeck exported an invalid GLB JSON chunk.")
        document = json.loads(handle.read(json_size))
    hair = next((mesh for mesh in document.get("meshes", []) if mesh.get("name") == "hair_cards"), None)
    if not hair or not hair.get("primitives"):
        raise RuntimeError("HairDeck exported no hair-card mesh.")
    for primitive in hair["primitives"]:
        attrs = primitive.get("attributes", {})
        if not {"POSITION", "TEXCOORD_0", "COLOR_0"}.issubset(attrs):
            raise RuntimeError("The exported hair cards lost their positions, UVs, or vertex colors.")
        if primitive.get("mode", 4) != 4:
            raise RuntimeError("HairDeck must export triangle primitives.")
    scene = trimesh.load(str(path), force="scene", process=False)
    mesh = scene.geometry.get("hair_cards")
    if mesh is None or not len(mesh.vertices) or not len(mesh.faces):
        raise RuntimeError("HairDeck exported an empty hair-card mesh.")
    if not np.isfinite(mesh.vertices).all():
        raise RuntimeError("HairDeck exported non-finite vertex coordinates.")
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise RuntimeError("HairDeck exported invalid face indices.")
    return {"vertices": int(len(mesh.vertices)), "triangles": int(len(mesh.faces))}


def finalize_metadata(staging: Path, final: Path, options: dict, mesh_stats: dict) -> None:
    """Rewrite upstream's absolute output links before an atomic directory move."""
    info_path = staging / "info.json"
    with info_path.open(encoding="utf-8") as handle:
        info = json.load(handle)
    info["out_dir"] = str(final)
    artifact_fields = ("json", "tokens", "chains_json", "glb", "glb_nohead", "glb_chains", "glb_nohead_chains")
    for sample in info.get("samples", []):
        for name in artifact_fields:
            if sample.get(name):
                source = Path(sample[name]).resolve()
                relative = source.relative_to(staging.resolve())
                sample[name] = str(final / relative)
    info["modly"] = {
        "extension": "hairdeck",
        "version": manifest()["version"],
        "upstream_revision": UPSTREAM_REVISION,
        "host_contract_audited_at": HOST_REVISION,
        "parameters": options,
        "hair_mesh": mesh_stats,
        "primary_artifact": "hair.glb",
        "rigged": False,
        "coordinate_system": "metres; Y up; face toward +Z; canonical HairDeck head frame",
    }
    temporary = staging / "info.json.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(info_path)
