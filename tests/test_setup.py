"""Installer regressions that run without CUDA, weights or network access."""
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
SPEC = importlib.util.spec_from_file_location("hairdeck_setup_tests", ROOT / "setup.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def abi(system="linux", machine="x86_64", version=(3, 11)):
    return dict(version=list(version), implementation="cpython", bits=64,
                cache_tag="cpython-" + "".join(map(str, version)), soabi="test-soabi",
                debug=False, platform=system, machine=machine)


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
                    result = setup.select_lane(dict(cuda_version="12.9", gpu_sm=121), abi(system, arch, version))
                    self.assertEqual(result["cuda"], runtime)
                    self.assertEqual(result["torchvision"], "0.23.0" if arch == "aarch64" else "0.23.0+cu128")

    def test_cuda_encodings_and_rejected_lanes(self):
        for value in (128, "128", "12.8", 12.8, "cu128"):
            self.assertEqual(setup.normalize_cuda(value), 128)
        for config in (dict(gpu_sm=75), dict(cuda_version=124), dict(accelerator="rocm"),
                       dict(torch_flavor="cpu"), dict(torch_index_url="https://download.pytorch.org/whl/cpu")):
            with self.subTest(config=config), self.assertRaises(RuntimeError):
                setup.select_lane(config, abi())
        with self.assertRaises(RuntimeError):
            setup.select_lane(dict(cuda_version=128), abi(machine="aarch64"))
        with self.assertRaises(RuntimeError):
            setup.select_lane({}, abi("win32", "arm64"))
        with self.assertRaises(RuntimeError):
            setup.select_lane({}, abi(version=(3, 13)))
        with self.assertRaises(RuntimeError):
            setup.select_lane({}, dict(abi(), debug=True))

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


if __name__ == "__main__":
    unittest.main()
