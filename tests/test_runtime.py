"""CPU contract tests; these do not claim learned inference or GPU compatibility.

Set HAIRDECK_TEST_UPSTREAM to the pinned HairDeck checkout for the real, tiny
geometry-export test. It uses synthetic cards and downloads no model weights.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hairdeck_runtime as runtime


class ParameterTests(unittest.TestCase):
    def test_ui_defaults_and_runtime_agree(self):
        node = runtime.manifest()["nodes"][0]
        schema_defaults = {item["id"]: item["default"] for item in node["params_schema"]}
        self.assertEqual(schema_defaults, runtime.DEFAULTS)
        self.assertEqual(node["param_defaults"], runtime.DEFAULTS)
        self.assertEqual(runtime.parse_params(None), runtime.parse_params(schema_defaults))
        self.assertEqual(runtime.parse_params({}), {
            "seed": 0, "steps": 50, "guidance": 2.0,
            "colors": True, "chains": True, "include_head": False,
        })

    def test_ui_numeric_boundaries_are_enforced(self):
        for item in runtime.manifest()["nodes"][0]["params_schema"]:
            if item["type"] not in ("int", "float"):
                continue
            name, lower, upper = item["id"], item["min"], item["max"]
            for value in (lower, upper):
                with self.subTest(name=name, valid=value):
                    runtime.parse_params({name: value})
            for value in (lower - 1, upper + 1, float("nan"), float("inf"), True):
                with self.subTest(name=name, invalid=value), self.assertRaises(ValueError):
                    runtime.parse_params({name: value})

    def test_nonintegral_steps_and_invalid_boolean_are_rejected(self):
        for params in ({"steps": 1.5}, {"seed": 2.1}, {"guidance": None},
                       {"colors": "maybe"}, {"chains": None}, []):
            with self.subTest(params=params), self.assertRaises(ValueError):
                runtime.parse_params(params)

    def test_string_ui_values_and_random_seed(self):
        with mock.patch.object(runtime.secrets, "randbelow", return_value=12345) as random_seed:
            result = runtime.parse_params({"seed": "-1", "steps": "30", "guidance": "2.5",
                                           "colors": "FALSE", "chains": "yes", "include_head": True})
        self.assertEqual(result, {"seed": 12345, "steps": 30, "guidance": 2.5,
                                  "colors": False, "chains": True, "include_head": True})
        random_seed.assert_called_once_with(2147483648)


class WeightReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.models = Path(self.tmp.name) / "models"

    def populate_checks(self):
        # These sentinels exercise downloader readiness only, never model loading.
        for _, path in runtime.required_files(self.models):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"readiness sentinel, not a model")

    def test_missing_and_partial_weights_are_not_ready(self):
        expected = [str(relative.as_posix()) for relative, _ in runtime.required_files(self.models)]
        self.assertEqual(runtime.missing_weights(self.models), expected)
        self.populate_checks()
        self.assertEqual(runtime.missing_weights(self.models), [])
        items = list(runtime.required_files(self.models))
        items[0][1].write_bytes(b"")
        items[-1][1].unlink()
        self.assertEqual(runtime.missing_weights(self.models), [items[0][0].as_posix(), items[-1][0].as_posix()])
        with self.assertRaisesRegex(RuntimeError, "Modly > Models > HairDeck"):
            runtime.require_weights(self.models)

    def test_missing_check_does_not_import_inference_libraries(self):
        real_import = __import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "trimesh", "hairdeck", "huggingface_hub"}:
                raise AssertionError(f"Heavy/network-capable import while checking absent weights: {name}")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded_import):
            with self.assertRaisesRegex(RuntimeError, "download the weights"):
                runtime.require_weights(self.models)

    def test_symlink_check_is_not_accepted_as_downloaded(self):
        self.populate_checks()
        relative, check = next(runtime.required_files(self.models))
        target = Path(self.tmp.name) / "outside.safetensors"
        target.write_bytes(b"outside")
        check.unlink()
        try:
            check.symlink_to(target)
        except OSError:
            self.skipTest("This OS/user cannot create symlinks")
        self.assertIn(relative.as_posix(), runtime.missing_weights(self.models))


class EnvironmentTests(unittest.TestCase):
    def test_local_weights_offline_mode_and_previous_environment_are_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            old = {"HAIRDECK_ROOT": "old-root", "HAIRDECK_FAST": "1", "HF_HUB_OFFLINE": "0"}
            with mock.patch.dict(os.environ, old):
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    with runtime.runtime_environment(base / "models", base / "outputs"):
                        self.assertEqual(os.environ["HAIRDECK_WEIGHTS"], str((base / "models/third_party/weights").resolve()))
                        self.assertEqual(os.environ["HAIRDECK_RESULTS"], str((base / "outputs").resolve()))
                        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                        self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
                        self.assertEqual(os.environ["HAIRDECK_FAST"], "0")
                        raise RuntimeError("test failure")
                for key, value in old.items():
                    self.assertEqual(os.environ[key], value)

    def test_nested_and_moved_workspace_paths_do_not_linger(self):
        before = os.environ.get("HAIRDECK_RESULTS")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with runtime.runtime_environment(base / "m1", base / "o1"):
                with runtime.runtime_environment(base / "m2", base / "o2"):
                    self.assertEqual(os.environ["HAIRDECK_ROOT"], str((base / "m2").resolve()))
                    self.assertEqual(os.environ["HAIRDECK_RESULTS"], str((base / "o2").resolve()))
                self.assertEqual(os.environ["HAIRDECK_RESULTS"], str((base / "o1").resolve()))
        self.assertEqual(os.environ.get("HAIRDECK_RESULTS"), before)


class ObservableStages:
    """Only a lifecycle fixture; no model computation is represented here."""
    def prep(self):
        return "prep"

    def color_context(self):
        return "context"

    def sample(self):
        return "sample"

    def card_colors(self):
        return "colors"

    def chains(self):
        return "chains"


class ObserverTests(unittest.TestCase):
    def test_cancellation_escapes_upstream_optional_exception_fallback(self):
        pipeline = ObservableStages()
        event = threading.Event()
        fallback_used = []

        def cancel_on_color(pct, label):
            if pct == 76:
                event.set()

        with self.assertRaises(runtime.CancelPipeline):
            with runtime.observe_pipeline(pipeline, cancel_on_color, event):
                try:
                    pipeline.card_colors()
                except Exception:
                    fallback_used.append(True)
        self.assertFalse(fallback_used)
        self.assertNotIn("card_colors", pipeline.__dict__)
        self.assertEqual(pipeline.card_colors(), "colors")

    def test_monotonic_progress_and_instance_methods_are_restored_after_error(self):
        pipeline = ObservableStages()
        custom = lambda: "instance prep"
        pipeline.prep = custom
        progress = []
        with self.assertRaisesRegex(ValueError, "stage failure"):
            with runtime.observe_pipeline(pipeline, lambda pct, label: progress.append(pct), None):
                pipeline.prep()
                pipeline.sample()
                pipeline.prep()  # A repeated earlier stage must not move progress backwards.
                pipeline.chains()
                raise ValueError("stage failure")
        self.assertEqual(progress, sorted(progress))
        self.assertIs(pipeline.prep, custom)
        self.assertNotIn("chains", pipeline.__dict__)


class MetadataTests(unittest.TestCase):
    def test_paths_refer_to_final_directory_after_atomic_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            stage, final = base / ".stage", base / "finished"
            stage.mkdir()
            fields = ("json", "tokens", "chains_json", "glb", "glb_nohead", "glb_chains", "glb_nohead_chains")
            sample = {name: str(stage / (name + ".test")) for name in fields}
            (stage / "info.json").write_text(json.dumps({"out_dir": str(stage), "samples": [sample]}))
            params = runtime.parse_params({})
            runtime.finalize_metadata(stage, final, params, {"vertices": 12, "triangles": 8})
            data = json.loads((stage / "info.json").read_text())
            self.assertEqual(data["out_dir"], str(final))
            self.assertEqual(data["modly"]["parameters"], params)
            self.assertFalse(data["modly"]["rigged"])
            for value in data["samples"][0].values():
                self.assertTrue(Path(value).is_relative_to(final))
            self.assertFalse((stage / "info.json.tmp").exists())

    def test_metadata_rejects_artifacts_outside_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory) / ".stage"
            stage.mkdir()
            info = {"samples": [{"glb": str(Path(directory) / "unrelated.glb")}]}
            (stage / "info.json").write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                runtime.finalize_metadata(stage, Path(directory) / "final", {}, {})
            self.assertEqual(json.loads((stage / "info.json").read_text()), info)


class RealHairDeckExporterTests(unittest.TestCase):
    """Real upstream meshing/export on a tiny synthetic card; no learned model."""
    @classmethod
    def setUpClass(cls):
        upstream = Path(os.environ.get("HAIRDECK_TEST_UPSTREAM", ROOT / "vendor/hairdeck"))
        source = upstream / "hairdeck/infer/glb.py"
        if not source.is_file():
            raise unittest.SkipTest("Set HAIRDECK_TEST_UPSTREAM to the pinned HairDeck source for geometry tests")
        try:
            import numpy
            import trimesh
        except ImportError as exc:
            raise unittest.SkipTest(f"Install test geometry dependencies: {exc}") from exc
        cls.np, cls.trimesh = numpy, trimesh
        cls.namespace = "_hairdeck_real_export_tests"
        spec = importlib.util.spec_from_file_location(
            cls.namespace, upstream / "hairdeck/__init__.py",
            submodule_search_locations=[str(upstream / "hairdeck")],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[cls.namespace] = module
        spec.loader.exec_module(module)
        cls.export = importlib.import_module(cls.namespace + ".infer.glb")

    @classmethod
    def tearDownClass(cls):
        for name in list(sys.modules):
            if name == cls.namespace or name.startswith(cls.namespace + "."):
                del sys.modules[name]

    def make_glb(self, target):
        np = self.np
        seq = np.array([
            [0.00, 0.00, 0.0, 0.04, 0.005, 1, 0, 0],
            [0.00, 0.02, 0.0, 0.04, 0.005, 1, 0, 0],
            [0.01, 0.04, 0.0, 0.03, 0.005, 1, 0, 0],
        ], dtype=np.float64)
        colors = np.linspace([0.8, 0.1, 0.1], [0.1, 0.2, 0.9], 16)[None]
        mesh = self.export.hair_trimesh([(seq, 0)], [0.5, 0.2, 0.1], card_srgb=colors)
        self.export.write_glb(str(target), mesh)
        return mesh

    def test_real_upstream_uv_and_vertex_colors_survive_glb_export(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "card.glb"
            original = self.make_glb(target)
            stats = runtime.validate_glb(target)
            self.assertEqual(stats, {"vertices": len(original.vertices), "triangles": len(original.faces)})
            raw = target.read_bytes()
            json_length = struct.unpack_from("<I", raw, 12)[0]
            document = json.loads(raw[20:20 + json_length])
            primitive = next(m for m in document["meshes"] if m["name"] == "hair_cards")["primitives"][0]
            self.assertTrue({"POSITION", "TEXCOORD_0", "COLOR_0"} <= set(primitive["attributes"]))
            loaded = self.trimesh.load(str(target), force="scene", process=False).geometry["hair_cards"]
            self.np.testing.assert_allclose(loaded.visual.uv, original.visual.uv, atol=1e-6)
            self.np.testing.assert_array_equal(loaded.visual.vertex_attributes["color"],
                                               original.visual.vertex_attributes["color"])
            self.assertGreater(self.np.ptp(original.visual.vertex_attributes["color"][:, :3]), 0)

    def test_truncated_or_missing_uv_export_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "card.glb"
            self.make_glb(target)
            target.write_bytes(target.read_bytes()[:-4])
            with self.assertRaisesRegex(RuntimeError, "invalid GLB"):
                runtime.validate_glb(target)
            scene = self.trimesh.Scene()
            mesh = self.trimesh.creation.box()
            scene.add_geometry(mesh, node_name="hair_cards", geom_name="hair_cards")
            scene.export(str(target))
            with self.assertRaisesRegex(RuntimeError, "UVs, or vertex colors"):
                runtime.validate_glb(target)


if __name__ == "__main__":
    unittest.main()
