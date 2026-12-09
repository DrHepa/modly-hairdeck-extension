"""Exercise Modly's real GPU detector and launcher without installing packages.

MODLY_TEST_API selects the audited checkout. Node evaluates the launcher's
TypeScript template literal; its Python command transformation is then executed
unchanged. Node also executes the NVIDIA parser's unchanged JavaScript body.
Only the extension's package-install subprocess execution is captured.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("_hairdeck_setup_host_contract", ROOT / "setup.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class ActualHostLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        api = os.environ.get("MODLY_TEST_API")
        checkout = Path(api).parent if api else ROOT / "_modly-contract"
        source = checkout / "electron/main/setup-launcher.ts"
        if not source.is_file():
            if api:
                raise RuntimeError(f"The selected Modly checkout lacks setup-launcher.ts: {source}")
            raise unittest.SkipTest("Set MODLY_TEST_API to the audited host checkout for launcher tests")
        node = shutil.which("node")
        if node is None:
            raise unittest.SkipTest("Node is needed to evaluate Modly's actual TypeScript launcher literal")
        cls.node = node
        cls.gpu_source = checkout / "electron/main/gpu-detect.ts"
        script = """
const source = require('fs').readFileSync(process.argv[1], 'utf8');
const prefix = 'export const SETUP_LAUNCHER_SOURCE = ';
const start = source.indexOf(prefix);
if (start < 0) throw new Error('Modly launcher export not found');
const expression = source.slice(start + prefix.length).trim().replace(/;$/, '');
process.stdout.write(new Function('return (' + expression + ');')());
"""
        launcher = subprocess.check_output([node, "-e", script, str(source)], text=True)
        cls.launcher = launcher
        marker = "_OriginalPopen = subprocess.Popen"
        if marker not in launcher:
            raise RuntimeError("The Modly launcher changed; review its subprocess interception contract")
        cls.definitions = launcher.split(marker, 1)[0]

    def test_actual_host_cuda_hint_does_not_block_arm64_wheels(self):
        self.assertTrue(self.gpu_source.is_file(), f"Missing audited Modly GPU detector: {self.gpu_source}")
        # Execute the pinned host function's original JavaScript body. Only its
        # TypeScript signature is omitted; a changed signature fails explicitly.
        # This needs no transpiler or Node-specific TypeScript support.
        script = r"""
const source = require('fs').readFileSync(process.argv[1], 'utf8');
const signature = 'export function parseNvidiaSmi(stdout: string): { sm: number; cudaVersion: number } | null {';
const start = source.indexOf(signature);
if (start < 0) throw new Error('Review the changed Modly parseNvidiaSmi signature');
const remainder = source.slice(start + signature.length);
const end = remainder.search(/^\}/m);
if (end < 0) throw new Error('Modly parseNvidiaSmi function boundary not found');
const parse = new Function('stdout', remainder.slice(0, end));
const inputs = ['12.1, 570.133.20\n', '12.1, 575.57.08\n', '12.1, 580.95.05\n'];
process.stdout.write(JSON.stringify(inputs.map(input => ({input, parsed: parse(input)}))));
"""
        cases = json.loads(subprocess.check_output([self.node, "-e", script, str(self.gpu_source)], text=True))
        for case in cases:
            self.assertEqual(case["parsed"], dict(sm=121, cudaVersion=128))
            for version in ([3, 11], [3, 12]):
                with self.subTest(nvidia_smi=case["input"].strip(), python=version):
                    config = dict(accelerator="cuda", torch_flavor="cuda",
                                  gpu_sm=case["parsed"]["sm"], cuda_version=case["parsed"]["cudaVersion"])
                    abi = dict(version=version, implementation="cpython", bits=64,
                               debug=False, platform="linux", machine="aarch64")
                    lane = setup.select_lane(config, abi)
                    self.assertEqual(lane["host_cuda_hint"], 128)
                    self.assertEqual(lane["cuda"], "cu129")
                    self.assertEqual(lane["torch"], "2.8.0+cu129")
                    self.assertEqual(lane["torchvision"], "0.23.0")
                    self.assertEqual(lane["index"], "https://download.pytorch.org/whl/cu129")

    def transform(self, commands):
        env = {
            "MODLY_TORCH_FLAVOR": "rocm",
            "MODLY_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm7.2",
            "MODLY_TORCH_SPECS": json.dumps(["torch", "torchvision"]),
        }
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, "argv", ["launcher-test", str(ROOT / "setup.py")]):
            namespace = {}
            exec(compile(self.definitions, "<actual Modly setup launcher>", "exec"), namespace)
            return [namespace["_transform_command"](command) for command in commands]

    def test_explicit_torch_pins_are_rewritten_by_the_actual_host(self):
        command = [sys.executable, "-m", "pip", "install", "torch==2.11.0+rocm7.2",
                   "torchvision==0.26.0+rocm7.2", "--index-url", "https://download.pytorch.org/whl/rocm7.2"]
        transformed = self.transform([command])[0]
        self.assertIn("torch", transformed)
        self.assertIn("torchvision", transformed)
        self.assertNotIn("torch==2.11.0+rocm7.2", transformed)

    def test_complete_host_launcher_loads_setup_from_an_unrelated_directory(self):
        # An invalid payload deliberately stops before any pip/network/GPU work.
        # Reaching its validation proves sibling imports work under runpy.
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, "-c", self.launcher, str(ROOT / "setup.py"), "{}"],
                                    cwd=temporary, env=environment, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing setup setting: python_exe", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)

    def test_installer_stack_pins_survive_the_actual_host(self):
        abi = dict(version=[3, 11], implementation="cpython", bits=64,
                   cache_tag="cpython-311", soabi="test-soabi", debug=False,
                   platform="linux", machine="x86_64")
        lane = setup.select_lane(dict(accelerator="rocm", torch_flavor="rocm", gfx_target="gfx1151",
                                      torch_index_url="https://download.pytorch.org/whl/rocm7.2"), abi)
        commands = []

        def capture(command, *, capture=False, env=None):
            commands.append([str(part) for part in command])
            return "{}" if capture else None

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(setup, "run", side_effect=capture):
            constraints = setup.install_stack(Path(sys.executable), Path(temporary), lane)
            self.assertEqual(self.transform(commands), commands)
            installed_requirements = []
            for command in commands:
                if "-r" in command:
                    installed_requirements.extend(Path(command[command.index("-r") + 1]).read_text(encoding="utf-8").splitlines())
            expected = ["torch==" + lane["torch"], "torchvision==" + lane["torchvision"]]
            for pin in expected:
                self.assertIn(pin, installed_requirements)
                self.assertIn(pin, constraints.read_text(encoding="utf-8").splitlines())


if __name__ == "__main__":
    unittest.main()
