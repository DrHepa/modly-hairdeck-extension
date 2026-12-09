"""Backend routing tests; mocked capabilities do not certify GPU inference."""
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hairdeck_runtime as runtime


def torch_fixture(backend, *, available=True):
    return types.SimpleNamespace(
        version=types.SimpleNamespace(hip="7.2" if backend == "rocm" else None,
                                      cuda="12.8" if backend == "cuda" else None),
        cuda=types.SimpleNamespace(
            is_available=mock.Mock(return_value=available and backend in ("cuda", "rocm")),
            is_bf16_supported=mock.Mock(return_value=True),
            get_device_capability=mock.Mock(return_value=(8, 6)),
            get_device_name=mock.Mock(return_value="AMD Radeon" if backend == "rocm" else "NVIDIA GPU"),
            get_device_properties=mock.Mock(return_value=types.SimpleNamespace(gcnArchName="gfx1151:xnack-")),
            empty_cache=mock.Mock(),
        ),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(
            is_built=mock.Mock(return_value=backend == "mps"),
            is_available=mock.Mock(return_value=available and backend == "mps"),
            is_macos_or_newer=mock.Mock(return_value=True),
        )),
        mps=types.SimpleNamespace(empty_cache=mock.Mock()),
    )


class AcceleratorTests(unittest.TestCase):
    def test_rocm_routes_through_cuda_api_without_nvidia_capability_checks(self):
        torch = torch_fixture("rocm")
        with mock.patch.object(runtime.sys, "platform", "linux"), mock.patch.object(runtime.platform, "machine", return_value="x86_64"):
            info = runtime.accelerator_info(torch, expected="rocm")
        self.assertEqual(info["backend"], "rocm")
        self.assertEqual(info["device"], "cuda")
        self.assertEqual(info["offload"], "auto")
        self.assertEqual(info["gfx_target"], "gfx1151")
        torch.cuda.get_device_capability.assert_not_called()

    def test_nvidia_bf16_and_compute_capability_are_still_required(self):
        torch = torch_fixture("cuda")
        self.assertEqual(runtime.accelerator_info(torch)["device"], "cuda")
        torch.cuda.get_device_capability.return_value = (7, 5)
        with self.assertRaisesRegex(RuntimeError, "Ampere"):
            runtime.accelerator_info(torch)
        torch.cuda.get_device_capability.return_value = (8, 6)
        torch.cuda.is_bf16_supported.return_value = False
        with self.assertRaisesRegex(RuntimeError, "BF16"):
            runtime.accelerator_info(torch)

    def test_mps_uses_apple_device_and_no_cuda_offload(self):
        torch = torch_fixture("mps")
        with mock.patch.object(runtime.sys, "platform", "darwin"), mock.patch.object(runtime.platform, "machine", return_value="arm64"):
            info = runtime.accelerator_info(torch, expected="mps")
            self.assertEqual((info["device"], info["offload"]), ("mps", "off"))
            torch.backends.mps.is_macos_or_newer.return_value = False
            with self.assertRaisesRegex(RuntimeError, "macOS 14"):
                runtime.accelerator_info(torch)
        torch.cuda.get_device_capability.assert_not_called()
        torch.cuda.get_device_name.assert_not_called()

    def test_mps_rejects_rosetta_and_rocm_rejects_other_platforms(self):
        with mock.patch.object(runtime.sys, "platform", "darwin"), mock.patch.object(runtime.platform, "machine", return_value="x86_64"):
            with self.assertRaisesRegex(RuntimeError, "Apple Silicon"):
                runtime.accelerator_info(torch_fixture("mps"))
        for system, arch in (("win32", "AMD64"), ("linux", "aarch64")):
            with self.subTest(system=system, arch=arch), mock.patch.object(runtime.sys, "platform", system), mock.patch.object(runtime.platform, "machine", return_value=arch):
                with self.assertRaisesRegex(RuntimeError, "Linux x64"):
                    runtime.accelerator_info(torch_fixture("rocm"))

    def test_backend_mismatch_and_absent_gpu_fail_without_cpu_inference(self):
        with self.assertRaisesRegex(RuntimeError, "expected the rocm backend"):
            runtime.accelerator_info(torch_fixture("cuda"), expected="rocm")
        with self.assertRaisesRegex(RuntimeError, "CPU inference"):
            runtime.accelerator_info(torch_fixture("cpu"))
        with mock.patch.object(runtime.sys, "platform", "linux"), mock.patch.object(runtime.platform, "machine", return_value="x86_64"):
            with self.assertRaisesRegex(RuntimeError, "/dev/kfd"):
                runtime.accelerator_info(torch_fixture("rocm", available=False))
            torch = torch_fixture("rocm")
            torch.cuda.is_bf16_supported.return_value = False
            with self.assertRaisesRegex(RuntimeError, "BF16"):
                runtime.accelerator_info(torch)

    def test_cpu_diagnostics_identify_hip_build_without_a_gpu(self):
        torch = torch_fixture("rocm", available=False)
        info = runtime.accelerator_info(torch, expected="rocm", require_device=False)
        self.assertEqual(info["backend"], "rocm")
        self.assertIsNone(info["gpu"])
        self.assertIsNone(info["gfx_target"])
        torch.cuda.get_device_properties.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "expected the rocm backend"):
            runtime.accelerator_info(torch_fixture("cpu"), expected="rocm", require_device=False)

    def test_cleanup_releases_the_active_allocator(self):
        for backend in ("cuda", "rocm", "mps", "cpu"):
            with self.subTest(backend=backend):
                torch = torch_fixture(backend)
                runtime.release_accelerator_cache(torch)
                self.assertEqual(torch.cuda.empty_cache.call_count, int(backend in ("cuda", "rocm")))
                self.assertEqual(torch.mps.empty_cache.call_count, int(backend == "mps"))

    def test_environment_uses_mps_on_macos_and_restores_previous_values(self):
        old = {"HAIRDECK_DEVICE": "previous", "HAIRDECK_OFFLOAD": "on"}
        with mock.patch.dict(os.environ, old):
            with mock.patch.object(runtime.sys, "platform", "darwin"):
                with runtime.runtime_environment(ROOT / "models", ROOT / "outputs"):
                    self.assertEqual(os.environ["HAIRDECK_DEVICE"], "mps")
                    self.assertEqual(os.environ["HAIRDECK_OFFLOAD"], "off")
                    with runtime.runtime_environment(ROOT / "models", ROOT / "outputs", device="cuda"):
                        self.assertEqual(os.environ["HAIRDECK_DEVICE"], "cuda")
                        self.assertEqual(os.environ["HAIRDECK_OFFLOAD"], "auto")
                    self.assertEqual(os.environ["HAIRDECK_DEVICE"], "mps")
            for name, value in old.items():
                self.assertEqual(os.environ[name], value)


if __name__ == "__main__":
    unittest.main()
