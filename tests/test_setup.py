"""Installer regressions that run without CUDA, weights or network access."""
from contextlib import ExitStack
import importlib.util
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("hairdeck_setup_tests", ROOT / "setup.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def abi(system="linux", machine="x86_64", version=(3, 11)):
    return dict(version=list(version), implementation="cpython", bits=64,
                cache_tag="cpython-" + "".join(map(str, version)), soabi="test-soabi",
                debug=False, platform=system, machine=machine, macos="14.0" if system == "darwin" else "")


def zip_bytes(files):
    """Preserve literal member names, including invalid fixture names on Windows."""
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w") as archive:
        for path, content in files.items():
            info = zipfile.ZipInfo(path)
            info.filename = path  # ZipInfo otherwise normalizes Windows separators.
            archive.writestr(info, content)
    return result.getvalue()


class InstallerTests(unittest.TestCase):
    def test_modly_json_and_legacy_payloads(self):
        payload = dict(python_exe="C:/Program Files/Modly/python.exe", ext_dir="C:/Modelos/Extensión",
                       gpu_sm=120, cuda_version=128, accelerator="cuda", torch_flavor="cuda")
        self.assertEqual(setup.parse_args([json.dumps(payload)]), payload)
        parsed = setup.parse_args([payload["python_exe"], payload["ext_dir"], "120", "cu128"])
        self.assertEqual(setup.normalize_cuda(parsed["cuda_version"]), 128)
        with self.assertRaises(ValueError):
            setup.parse_args(['{"python_exe":"python"}'])

    def test_all_six_python_platform_lanes(self):
        for version in ((3, 11), (3, 12)):
            for system, arch, runtime in (("win32", "AMD64", "cu128"),
                                         ("linux", "x86_64", "cu128"),
                                         ("linux", "aarch64", "cu129")):
                with self.subTest(version=version, platform=system, arch=arch):
                    result = setup.select_lane(dict(cuda_version=128, gpu_sm=121), abi(system, arch, version))
                    self.assertEqual(result["cuda"], runtime)
                    self.assertEqual(result["torchvision"], "0.23.0" if arch == "aarch64" else "0.23.0+cu128")

    def test_cuda_encodings_and_rejected_lanes(self):
        for value in (128, "128", "12.8", 12.8, "cu128"):
            self.assertEqual(setup.normalize_cuda(value), 128)
        for config in (dict(gpu_sm=75), dict(accelerator="cpu"),
                       dict(torch_flavor="cpu"), dict(torch_index_url="https://download.pytorch.org/whl/cpu")):
            with self.subTest(config=config), self.assertRaises(RuntimeError):
                setup.select_lane(config, abi())
        with self.assertRaises(RuntimeError):
            setup.select_lane(dict(torch_index_url="https://download.pytorch.org/whl/cu128"), abi(machine="aarch64"))
        with self.assertRaises(RuntimeError):
            setup.select_lane({}, abi("win32", "arm64"))
        with self.assertRaises(RuntimeError):
            setup.select_lane({}, abi(version=(3, 13)))
        with self.assertRaises(RuntimeError):
            setup.select_lane({}, dict(abi(), debug=True))

    def test_spark_driver_hint_does_not_limit_the_arm64_runtime(self):
        for version in ((3, 11), (3, 12)):
            for value in (128, "128", "12.8", 12.8, "cu128", 124, 129, 130, 0, None):
                with self.subTest(version=version, cuda_hint=value):
                    config = dict(accelerator="cuda", torch_flavor="cuda", gpu_sm=121, cuda_version=value)
                    lane = setup.select_lane(config, abi("linux", "aarch64", version))
                    self.assertEqual(lane["host_cuda_hint"], setup.normalize_cuda(value))
                    self.assertEqual(lane["cuda"], "cu129")
                    self.assertEqual(lane["index"], "https://download.pytorch.org/whl/cu129")
                    self.assertEqual(lane["torch"], "2.8.0+cu129")
                    self.assertEqual(lane["torchvision"], "0.23.0")

    def test_spark_setup_still_requires_native_gpu_verification(self):
        # Removing the coarse hint gate must not turn a real CUDA/kernel
        # failure into a successful installation, even during Repair.
        for failure in (None, RuntimeError("CUDA initialization failed")):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                ext = Path(temporary).resolve()
                for name in ("manifest.json", "requirements.txt"):
                    (ext / name).write_text("{}" if name.endswith(".json") else "", encoding="utf-8")
                state = ext / ".setup-state.json"
                state.write_text('{"previous": "success"}', encoding="utf-8")
                python = Path(sys.executable).absolute()
                config = dict(python_exe=str(python), ext_dir=str(ext), accelerator="cuda", torch_flavor="cuda",
                              gpu_sm=121, cuda_version=128)
                interpreter = abi("linux", "aarch64")
                stack.enter_context(patch.object(setup, "probe", return_value=interpreter))
                stack.enter_context(patch.object(setup, "ensure_venv", return_value=(python, None)))
                stack.enter_context(patch.object(setup, "run"))
                stack.enter_context(patch.object(setup, "install_stack", return_value=ext / "constraints.txt"))
                stack.enter_context(patch.object(setup, "install_source"))
                verifier = stack.enter_context(patch.object(setup, "verify_environment", side_effect=failure,
                                                            return_value={"native_ops": "PASS"}))
                if failure is None:
                    setup.main([json.dumps(config)])
                    record = json.loads(state.read_text(encoding="utf-8"))
                    self.assertEqual(record["lane"]["host_cuda_hint"], 128)
                    self.assertEqual(record["lane"]["cuda"], "cu129")
                    self.assertEqual(record["verification"]["native_ops"], "PASS")
                else:
                    with self.assertRaisesRegex(RuntimeError, "CUDA initialization failed"):
                        setup.main([json.dumps(config)])
                    self.assertFalse(state.exists())
                verifier.assert_called_once_with(python, ext, backend="cuda", lane=setup.select_lane(config, interpreter))

    def test_mps_and_rocm_python_lanes_use_their_own_stack(self):
        for version in ((3, 11), (3, 12)):
            with self.subTest(version=version, backend="mps"):
                lane = setup.select_lane(dict(accelerator="mps", torch_flavor="cpu"), abi("darwin", "arm64", version))
                self.assertEqual((lane["torch"], lane["torchvision"]), ("2.8.0", "0.23.0"))
                self.assertEqual(lane["index"], "https://pypi.org/simple")
                self.assertIsNone(lane["triton_package"])
                self.assertEqual(setup.select_lane({}, abi("darwin", "arm64", version))["backend"], "mps")
            with self.subTest(version=version, backend="rocm"):
                lane = setup.select_lane(dict(accelerator="rocm", torch_flavor="rocm", gfx_target="gfx1151:sramecc-",
                                               gpu_sm=0, cuda_version=0,
                                               torch_index_url="https://download.pytorch.org/whl/rocm7.2/"), abi(version=version))
                self.assertEqual((lane["torch"], lane["torchvision"]), ("2.11.0+rocm7.2", "0.26.0+rocm7.2"))
                self.assertEqual((lane["triton_package"], lane["triton_version"]), ("triton-rocm", "3.6.0"))
                self.assertEqual(lane["gfx_target"], "gfx1151")
                self.assertIsNone(lane["cuda"])
                self.assertEqual(setup.select_lane(dict(torch_flavor="rocm"), abi(version=version))["backend"], "rocm")

    def test_backend_platform_and_index_mismatches_are_actionable(self):
        cases = [
            (dict(accelerator="mps", torch_flavor="cpu"), abi()),
            (dict(accelerator="mps", torch_flavor="cuda"), abi("darwin", "arm64")),
            ({}, abi("darwin", "x86_64")),
            ({}, dict(abi("darwin", "arm64"), macos="13.6")),
            (dict(accelerator="rocm", torch_flavor="rocm"), abi("win32", "AMD64")),
            (dict(accelerator="rocm", torch_flavor="rocm"), abi("linux", "aarch64")),
            (dict(accelerator="rocm", torch_flavor="cuda"), abi()),
            (dict(accelerator="rocm", torch_index_url="https://download.pytorch.org/whl/rocm6.4"), abi()),
            (dict(accelerator="rocm", torch_index_url="https://download.pytorch.org/whl/cu128"), abi()),
            (dict(torch_index_url="https://download.pytorch.org/whl/cpu"), abi("darwin", "arm64")),
        ]
        for config, interpreter in cases:
            with self.subTest(config=config, interpreter=interpreter), self.assertRaises(RuntimeError):
                setup.select_lane(config, interpreter)
        with self.assertRaisesRegex(ValueError, "gfx_target"):
            setup.select_lane(dict(accelerator="rocm", gfx_target="not-an-architecture"), abi())
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            setup.select_lane(dict(accelerator="rocm", torch_index_url="http://download.pytorch.org/whl/rocm7.2"), abi())

    def test_repair_replaces_overlapping_triton_providers(self):
        lanes = [setup.select_lane(dict(accelerator="rocm"), abi()),
                 setup.select_lane({}, abi()),
                 setup.select_lane({}, abi("darwin", "arm64"))]
        for lane in lanes:
            with self.subTest(backend=lane["backend"]), tempfile.TemporaryDirectory() as temporary:
                calls = []

                def fake_run(args, *, capture=False, **kwargs):
                    calls.append([str(x) for x in args])
                    return json.dumps({"triton": "3.4.0", "triton-rocm": "3.6.0"}) if capture else None

                with patch.object(setup, "run", side_effect=fake_run):
                    constraints = setup.install_stack(Path("python"), Path(temporary), lane)
                uninstall = next(args for args in calls if "uninstall" in args)
                self.assertEqual(set(uninstall[5:]), {"triton", "triton-rocm"})
                pins = constraints.read_text().splitlines()
                self.assertIn("torch==" + lane["torch"], pins)
                self.assertIn("torchvision==" + lane["torchvision"], pins)
                if lane["triton_package"]:
                    self.assertIn(lane["triton_package"] + "==" + lane["triton_version"], pins)
                else:
                    self.assertFalse(any("triton" in pin for pin in pins))
                installs = [args for args in calls if "install" in args]
                self.assertTrue(all("-r" in args and "-c" in args for args in installs))
                self.assertFalse(any(arg.startswith("torch==") for args in installs for arg in args))

    def test_arm64_cuda_repair_forces_the_cuda_torchvision_wheel(self):
        lane = setup.select_lane({}, abi("linux", "aarch64"))
        with tempfile.TemporaryDirectory() as temporary, patch.object(setup, "run", return_value="{}") as run:
            setup.install_stack(Path("python"), Path(temporary), lane)
            forced = next(call.args[0] for call in run.call_args_list if "--force-reinstall" in call.args[0])
            self.assertEqual(forced[forced.index("--index-url") + 1], "https://download.pytorch.org/whl/cu129")
            self.assertEqual(Path(forced[forced.index("-r") + 1]).read_text(), "torchvision==0.23.0\n")

    def test_abi_mismatch_requires_new_environment(self):
        first = abi()
        self.assertTrue(setup.same_abi(first, abi(machine="AMD64")))
        self.assertFalse(setup.same_abi(first, abi(version=(3, 12))))
        self.assertFalse(setup.same_abi(first, abi(machine="aarch64")))
        changed = dict(first, soabi="other-soabi")
        self.assertFalse(setup.same_abi(first, changed))

    def test_existing_unmanaged_directory_is_not_deleted(self):
        with tempfile.TemporaryDirectory() as temporary:
            ext = Path(temporary)
            (ext / "venv").mkdir()
            keep = ext / "venv" / "important.txt"
            keep.write_text("keep", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                setup.ensure_venv(Path(sys.executable), ext, abi())
            self.assertEqual(keep.read_text(), "keep")

    def test_archive_validation_rejects_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for filename in ("src/../../outside.py", "/src/file.py", "src/C:/file.py", "src/../file.py", "src\\file.py"):
                archive = root / "bad.zip"
                archive.write_bytes(zip_bytes({filename: "bad"}))
                with self.subTest(filename=filename):
                    with zipfile.ZipFile(archive) as source:
                        self.assertEqual(source.infolist()[0].orig_filename, filename)
                    with self.assertRaises(ValueError):
                        setup.extract_source(archive, root / "target", "src")
            archive = root / "link.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                info = zipfile.ZipInfo("src/link")
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                stream.writestr(info, "../outside")
            with self.assertRaises(ValueError):
                setup.extract_source(archive, root / "target", "src")
            self.assertFalse((root / "outside.py").exists())

    def test_source_install_repair_and_checksum_failure(self):
        revision = "a" * 40
        content = zip_bytes({f"sample-{revision}/runtime.py": "VALUE = 1\n", f"sample-{revision}/LICENSE": "Example"})
        spec = dict(repo="example/sample", commit=revision,
                    sha256=setup.hashlib.sha256(content).hexdigest(), required=["runtime.py", "LICENSE"])
        with tempfile.TemporaryDirectory() as temporary, patch.dict(setup.SOURCES, sample=spec):
            vendor = Path(temporary) / "vendor"
            with patch.object(setup.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(content)) as download:
                setup.install_source(vendor, "sample")
                setup.install_source(vendor, "sample")
                self.assertEqual(download.call_count, 1, "Repair should reuse intact pinned source.")
                source_file = vendor / "sample" / "runtime.py"
                source_file.write_text("damaged", encoding="utf-8")
                setup.install_source(vendor, "sample")
                self.assertEqual(download.call_count, 2)
                self.assertEqual(source_file.read_text(), "VALUE = 1\n")
            with patch.object(setup.urllib.request, "urlopen", return_value=io.BytesIO(b"invalid")):
                source_file.write_text("old source", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "checksum"):
                    setup.install_source(vendor, "sample")
                self.assertEqual(source_file.read_text(), "old source", "Failed acquisition must preserve the previous source.")

    def test_sam3_mps_repair_tracks_patch_identity_and_all_changed_files(self):
        revision = "b" * 40
        files = {f"sample-{revision}/{name}": "original\n" for name in setup.SAM3_MPS_FILES}
        files[f"sample-{revision}/LICENSE"] = "Example"
        content = zip_bytes(files)
        spec = dict(repo="example/sample", commit=revision,
                    sha256=setup.hashlib.sha256(content).hexdigest(), required=["LICENSE"])

        def patch_sources(python, hairdeck, source):
            for name in setup.SAM3_MPS_FILES:
                (source / name).write_text("patched\n")

        with tempfile.TemporaryDirectory() as temporary, patch.dict(setup.SOURCES, sam3=spec):
            vendor = Path(temporary) / "vendor"
            with patch.object(setup.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(content)) as download, \
                    patch.object(setup, "apply_sam3_mps", side_effect=patch_sources) as apply:
                setup.install_source(vendor, "sam3", backend="mps", python=Path(sys.executable))
                setup.install_source(vendor, "sam3", backend="mps", python=Path(sys.executable))
                self.assertEqual(download.call_count, 1)
                self.assertEqual(apply.call_count, 1)
                stamp = vendor / "sam3/.modly-source.json"
                record = json.loads(stamp.read_text())
                self.assertEqual(record["patch_id"], setup.SAM3_MPS_PATCH_ID)
                self.assertTrue(set(setup.SAM3_MPS_FILES).issubset(record["required_hashes"]))
                changed = vendor / "sam3" / setup.SAM3_MPS_FILES[-1]
                changed.write_text("damaged")
                setup.install_source(vendor, "sam3", backend="mps", python=Path(sys.executable))
                self.assertEqual(download.call_count, 2)
                self.assertEqual(changed.read_text(), "patched\n")
                setup.install_source(vendor, "sam3", backend="cuda", python=Path(sys.executable))
                self.assertEqual(download.call_count, 3)
                self.assertIsNone(json.loads(stamp.read_text())["patch_id"])
                self.assertEqual(changed.read_text(), "original\n")
                apply.side_effect = RuntimeError("patch failed")
                with self.assertRaisesRegex(RuntimeError, "patch failed"):
                    setup.install_source(vendor, "sam3", backend="mps", python=Path(sys.executable))
                self.assertIsNone(json.loads(stamp.read_text())["patch_id"])
                self.assertEqual(changed.read_text(), "original\n", "Patch failure must preserve installed source.")


if __name__ == "__main__":
    unittest.main()
