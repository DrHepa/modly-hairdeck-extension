"""Adapter lifecycle tests with a deliberately fake inference pipeline.

These tests prove host/lifecycle behavior, not model quality or GPU inference.
Set MODLY_TEST_API to a real Modly api/ source directory to use its BaseGenerator;
otherwise an explicitly minimal contract fixture is used. No host code is shipped.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hairdeck_runtime as runtime


def load_generator_under_test():
    api = os.environ.get("MODLY_TEST_API")
    if api:
        base_path = Path(api) / "services/generators/base.py"
        if not base_path.is_file():
            raise RuntimeError(f"MODLY_TEST_API does not contain services/generators/base.py: {api}")
        spec = importlib.util.spec_from_file_location("_modly_real_base_tests", base_path)
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
    else:
        base = types.ModuleType("_modly_minimal_contract_fixture")

        class GenerationCancelled(Exception):
            pass

        class BaseGenerator:
            def __init__(self, model_dir, outputs_dir):
                self.model_dir, self.outputs_dir = model_dir, outputs_dir
                self._model = None

            def is_loaded(self):
                return self._model is not None

            def unload(self):
                self._model = None

            def _check_cancelled(self, event):
                if event is not None and event.is_set():
                    raise GenerationCancelled()

            def _report(self, callback, pct, message):
                if callback:
                    callback(pct, message)

        base.BaseGenerator, base.GenerationCancelled = BaseGenerator, GenerationCancelled
    aliases = {"services": types.ModuleType("services"),
               "services.generators": types.ModuleType("services.generators"),
               "services.generators.base": base}
    spec = importlib.util.spec_from_file_location("_hairdeck_generator_tests", ROOT / "generator.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, aliases):
        spec.loader.exec_module(module)
    return module, base


generator, host_base = load_generator_under_test()


class FakeInferencePipeline:
    """Produces simple byte fixtures solely for transaction/lifecycle assertions."""
    def __init__(self, failure=None, cancel_stage=None, event=None):
        self.failure, self.cancel_stage, self.event = failure, cancel_stage, event
        self.calls = []
        self.clear_image_cache = mock.Mock()
        self.residency = types.SimpleNamespace(release=mock.Mock())

    def stage(self, name):
        if self.failure == name:
            raise RuntimeError(f"test failure in {name}")
        if self.cancel_stage == name:
            self.event.set()

    def prep(self):
        self.stage("prep")

    def color_context(self):
        self.stage("color_context")

    def sample(self):
        self.stage("sample")

    def card_colors(self):
        self.stage("card_colors")

    def chains(self):
        self.stage("chains")

    def run(self, image, **kwargs):
        out = Path(kwargs["out_dir"])
        self.calls.append({**kwargs, "environment_output": os.environ.get("HAIRDECK_RESULTS")})
        self.prep()
        if kwargs["colors"]:
            self.color_context()
        self.sample()
        colors, chains, notes = kwargs["colors"], kwargs["chains"], []
        if colors:
            try:
                self.card_colors()
            except Exception as exc:  # Model the upstream's optional-stage fallback.
                colors = False
                notes.append(str(exc))
        if chains:
            try:
                self.chains()
            except Exception as exc:
                chains = False
                notes.append(str(exc))
        paths = {"glb": str(out / "with_head.glb"), "glb_nohead": str(out / "without_head.glb"),
                 "json": str(out / "cards.json"), "tokens": str(out / "tokens.npy"),
                 "chains_json": str(out / "chains.json") if chains else None}
        for name, path in paths.items():
            if path:
                Path(path).write_bytes(("fixture:" + name).encode())
        sample = dict(paths, n_meshed=1, n_cards=1, n_chains=1 if chains else None, colors=colors,
                      glb_chains=None, glb_nohead_chains=None, seed=kwargs["seed"])
        result = {"ok": True, "samples": [sample], "out_dir": str(out), "notes": notes}
        (out / "info.json").write_text(json.dumps(result))
        return result


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.models, self.outputs = self.base / "models", self.base / "outputs"
        for _, path in runtime.required_files(self.models):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"readiness sentinel, not weights")
        self.subject = generator.HairDeckGenerator(self.models, self.outputs)
        self.pipelines = []
        self.next_failure = None
        self.next_cancel_stage = None
        self.event = threading.Event()

        def fake_load():
            pipeline = FakeInferencePipeline(self.next_failure, self.next_cancel_stage, self.event)
            self.pipelines.append(pipeline)
            self.subject._model = pipeline

        self.load_patch = mock.patch.object(self.subject, "_load_pipeline", side_effect=fake_load)
        self.load_call = self.load_patch.start()
        self.addCleanup(self.load_patch.stop)
        source_patch = mock.patch.object(generator, "prepare_sources")
        self.sources_call = source_patch.start()
        self.addCleanup(source_patch.stop)
        validation = mock.patch.object(generator, "validate_glb", return_value={"vertices": 12, "triangles": 8})
        self.validate_call = validation.start()
        self.addCleanup(validation.stop)
        self.addCleanup(self.subject.unload)

    @staticmethod
    def image_bytes():
        from PIL import Image
        stream = io.BytesIO()
        with Image.new("RGBA", (8, 8), (120, 70, 40, 220)) as image:
            image.save(stream, format="PNG")
        return stream.getvalue()

    def test_real_host_contract_is_used_when_requested(self):
        api = os.environ.get("MODLY_TEST_API")
        self.assertIsInstance(self.subject, host_base.BaseGenerator)
        if api:
            self.assertEqual(Path(host_base.__file__).resolve(),
                             (Path(api) / "services/generators/base.py").resolve())

    def test_missing_weights_fail_before_sources_or_heavy_load(self):
        next(runtime.required_files(self.models))[1].unlink()
        self.assertFalse(self.subject.is_downloaded())
        with self.assertRaisesRegex(RuntimeError, "download the weights"):
            self.subject.load()
        self.sources_call.assert_not_called()
        self.load_call.assert_not_called()
        self.assertFalse(self.subject.is_loaded())

    def test_load_is_idempotent_and_unload_releases_pipeline(self):
        self.subject.load()
        self.subject.load()
        self.load_call.assert_called_once_with()
        self.assertTrue(self.subject.is_loaded())
        pipeline = self.pipelines[0]
        self.subject.unload()
        self.assertFalse(self.subject.is_loaded())
        pipeline.clear_image_cache.assert_called_once_with()
        pipeline.residency.release.assert_called_once_with()
        self.subject.unload()
        pipeline.residency.release.assert_called_once_with()

    def test_real_loader_passes_the_selected_device_and_offload_to_upstream(self):
        for backend, device, offload in (("cuda", "cuda", "auto"), ("rocm", "cuda", "auto"), ("mps", "mps", "off")):
            with self.subTest(backend=backend):
                pipeline = types.SimpleNamespace(color=object(), chain=object(),
                    clear_image_cache=mock.Mock(), residency=types.SimpleNamespace(release=mock.Mock()))
                constructor = mock.Mock(return_value=pipeline)
                upstream = types.ModuleType("hairdeck.infer.image")
                upstream.Pipeline = constructor
                info = {"backend": backend, "device": device, "offload": offload}
                with mock.patch.object(generator, "accelerator_info", return_value=info), mock.patch.dict(sys.modules, {"hairdeck.infer.image": upstream}):
                    generator.HairDeckGenerator._load_pipeline(self.subject)
                constructor.assert_called_once_with(device=device, offload=offload, colors=True, chains=True,
                    out_root=str(self.subject.outputs_dir.resolve()))
                self.assertIs(self.subject._model, pipeline)
                self.subject.unload()

    def test_bad_image_or_parameters_do_not_load_models(self):
        for data, params in ((b"not an image", {}), (b"", {}), (self.image_bytes(), {"steps": 0})):
            with self.subTest(data_length=len(data), params=params), self.assertRaises(ValueError):
                self.subject.generate(data, params)
        self.load_call.assert_not_called()
        self.assertFalse(self.outputs.exists())

    def test_cancel_before_work_does_not_load(self):
        self.event.set()
        with self.assertRaises(generator.GenerationCancelled):
            self.subject.generate(b"must not decode", {}, cancel_event=self.event)
        self.load_call.assert_not_called()

    def test_cancel_during_load_unloads_new_pipeline(self):
        original_loader = self.load_call.side_effect

        def cancel_after_load():
            original_loader()
            self.event.set()

        self.load_call.side_effect = cancel_after_load
        with self.assertRaises(generator.GenerationCancelled):
            self.subject.generate(self.image_bytes(), {}, cancel_event=self.event)
        self.assertFalse(self.subject.is_loaded())
        self.pipelines[0].residency.release.assert_called_once_with()
        self.assertFalse(self.outputs.exists() and any(self.outputs.iterdir()))

    def test_failed_load_closes_decoded_image(self):
        image = mock.Mock()
        with mock.patch.object(self.subject, "_decode_image", return_value=image):
            self.load_call.side_effect = RuntimeError("load failed")
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                self.subject.generate(b"image decoded by fixture", {})
        image.close.assert_called_once_with()
        self.assertFalse(self.subject.is_loaded())

    def test_cancellation_in_optional_stage_cleans_transaction(self):
        self.next_cancel_stage = "card_colors"
        with self.assertRaises(generator.GenerationCancelled):
            self.subject.generate(self.image_bytes(), {}, cancel_event=self.event)
        self.assertFalse(self.subject.is_loaded())
        self.assertEqual(list(self.outputs.iterdir()), [])
        self.assertNotIn("card_colors", self.pipelines[0].__dict__)
        self.pipelines[0].residency.release.assert_called_once_with()

    def test_stage_failure_then_retry_recovers(self):
        self.next_failure = "sample"
        with self.assertRaisesRegex(RuntimeError, "test failure in sample"):
            self.subject.generate(self.image_bytes(), {})
        self.assertFalse(self.subject.is_loaded())
        self.assertEqual(list(self.outputs.iterdir()), [])
        self.next_failure = None
        output = self.subject.generate(self.image_bytes(), {})
        self.assertTrue(output.is_file())
        self.assertTrue(self.subject.is_loaded())
        self.assertEqual(len(self.pipelines), 2)

    def test_upstream_color_and_chain_fallbacks_are_not_reported_as_success(self):
        for stage, message in (("card_colors", "color stage failed"), ("chains", "chain stage failed")):
            self.next_failure = stage
            with self.subTest(stage=stage), self.assertRaisesRegex(RuntimeError, message):
                self.subject.generate(self.image_bytes(), {})
            self.assertFalse(self.subject.is_loaded())
            self.assertEqual(list(self.outputs.iterdir()), [])

    def test_atomic_output_metadata_and_monotonic_progress(self):
        progress = []

        def report(pct, message):
            progress.append(pct)
            if pct == 94:
                self.assertFalse(any(path.name.startswith("hairdeck_") for path in self.outputs.iterdir()))

        output = self.subject.generate(self.image_bytes(), {"seed": 37}, progress_cb=report)
        self.assertEqual(output.read_bytes(), b"fixture:glb_nohead")
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 100)
        self.assertFalse(any(path.name.startswith(".hairdeck-") for path in self.outputs.iterdir()))
        info = json.loads((output.parent / "info.json").read_text())
        self.assertEqual(info["out_dir"], str(output.parent))
        self.assertEqual(info["modly"]["parameters"]["seed"], 37)
        for key in ("glb", "glb_nohead", "json", "tokens", "chains_json"):
            artifact = Path(info["samples"][0][key])
            self.assertTrue(artifact.is_relative_to(output.parent))
            self.assertTrue(artifact.is_file())

    def test_moved_outputs_directory_is_used_by_loaded_pipeline(self):
        first = self.subject.generate(self.image_bytes(), {})
        self.subject.outputs_dir = self.base / "new workspace" / "outputs"
        second = self.subject.generate(self.image_bytes(), {"include_head": "true"})
        self.assertTrue(first.is_file())
        self.assertTrue(second.is_relative_to(self.subject.outputs_dir.resolve()))
        self.assertEqual(second.read_bytes(), b"fixture:glb")
        self.assertEqual(len(self.pipelines), 1)
        self.assertEqual(self.pipelines[0].calls[-1]["environment_output"], str(self.subject.outputs_dir.resolve()))

    def test_invalid_export_does_not_commit_output(self):
        self.validate_call.side_effect = RuntimeError("invalid exported geometry")
        with self.assertRaisesRegex(RuntimeError, "invalid exported geometry"):
            self.subject.generate(self.image_bytes(), {})
        self.assertFalse(self.subject.is_loaded())
        self.assertEqual(list(self.outputs.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
