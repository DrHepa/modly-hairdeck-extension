"""Real pinned-source patch regressions; no checkpoints or inference required.

HAIRDECK_TEST_UPSTREAM and SAM3_TEST_UPSTREAM can select the audited source
checkouts. The repository's vendor directories are used when they are available.
Each test operates on its own copy of the affected SAM 3 source files.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source_patches import SAM3_MPS_FILES, apply_sam3_mps


# Audited results of the upstream patch on SAM 3@0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc.
# Hash text with normalized newlines: Windows writes CRLF when this source-only
# regression runs there, while the actual macOS installation writes LF.
PATCHED_TEXT_SHA256 = {
    "sam3/model_builder.py": "a6327e9d99b497f512226a919970a2a753b3b37777a98f45d8f476cb5af666dd",
    "sam3/model/decoder.py": "434cdf5fa94541cf8880d774fb451c8e6fe155281aed997076a27e8b0855b701",
    "sam3/perflib/fused.py": "ba89e8be974a517fa512f81cce4640cc83f85dde778b574bd6ab5d7536934b89",
    "sam3/model/geometry_encoders.py": "27ebff2d4cc6ce7ede649ff6d1bc1f73afa6cf54d2b2725880c80cb123e0b5c0",
    "sam3/model/sam3_image.py": "a2f9256d79d58ac8533ccc78da1ab8a4cd2b3e053f960a3a1228145880c849c2",
}


def snapshot(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


class RealSam3MpsPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hairdeck = Path(os.environ.get("HAIRDECK_TEST_UPSTREAM", ROOT / "vendor/hairdeck"))
        cls.sam3 = Path(os.environ.get("SAM3_TEST_UPSTREAM", ROOT / "vendor/sam3"))
        if not (cls.hairdeck / "scripts/setup/patch_sam3_mps.py").is_file():
            raise unittest.SkipTest("Set HAIRDECK_TEST_UPSTREAM to the pinned HairDeck source for patch tests")
        if not all((cls.sam3 / name).is_file() for name in SAM3_MPS_FILES):
            raise unittest.SkipTest("Set SAM3_TEST_UPSTREAM to the pinned SAM 3 source for patch tests")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.staging = self.base / "staged sources" / "sam3"
        for name in SAM3_MPS_FILES:
            destination = self.staging / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.sam3 / name, destination)
        (self.staging / "untouched.txt").write_bytes(b"not part of the patch")

    def test_real_patch_is_idempotent_and_uses_only_the_staged_source(self):
        unrelated = self.base / "existing model directory"
        unrelated.mkdir()
        (unrelated / "sam3.pt").write_bytes(b"sentinel; not model weights")
        previous = snapshot(unrelated)
        original_files = set(snapshot(self.staging))
        with mock.patch.dict(os.environ, {
            "HAIRDECK_ROOT": str(unrelated),
            "HAIRDECK_SAM3_REPO": str(unrelated),
            "HF_HUB_OFFLINE": "0",
            "TRANSFORMERS_OFFLINE": "0",
        }):
            apply_sam3_mps(sys.executable, self.hairdeck, self.staging)
            first = snapshot(self.staging)
            apply_sam3_mps(sys.executable, self.hairdeck, self.staging)
            self.assertEqual(os.environ["HAIRDECK_ROOT"], str(unrelated))
            self.assertEqual(os.environ["HAIRDECK_SAM3_REPO"], str(unrelated))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
        self.assertEqual(first, snapshot(self.staging))
        self.assertEqual(original_files, set(first))
        self.assertEqual(first["untouched.txt"], b"not part of the patch")
        self.assertEqual(previous, snapshot(unrelated))
        for name, expected in PATCHED_TEXT_SHA256.items():
            with self.subTest(path=name):
                text = (self.staging / name).read_text(encoding="utf-8")
                self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), expected)

    def test_changed_patch_is_rejected_before_touching_sources(self):
        altered = self.base / "altered hairdeck"
        script = altered / "scripts/setup/patch_sam3_mps.py"
        script.parent.mkdir(parents=True)
        script.write_bytes((self.hairdeck / "scripts/setup/patch_sam3_mps.py").read_bytes() + b"\n")
        before = snapshot(self.staging)
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            apply_sam3_mps(sys.executable, altered, self.staging)
        self.assertEqual(snapshot(self.staging), before)

    def test_missing_source_is_reported_before_other_files_are_patched(self):
        (self.staging / "sam3/model/sam3_image.py").unlink()
        before = snapshot(self.staging)
        with self.assertRaisesRegex(RuntimeError, "incomplete.*sam3/model/sam3_image.py"):
            apply_sam3_mps(sys.executable, self.hairdeck, self.staging)
        self.assertEqual(snapshot(self.staging), before)

    def test_unexpected_source_is_not_accepted_as_patched(self):
        (self.staging / "sam3/model/decoder.py").write_text("# Incompatible source revision\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "(?s)patch failed.*UNEXPECTED sam3/model/decoder.py"):
            apply_sam3_mps(sys.executable, self.hairdeck, self.staging)


if __name__ == "__main__":
    unittest.main()
