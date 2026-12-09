"""Apply the pinned upstream SAM 3 compatibility patch without fetching assets.

The installer calls this on its staged source tree before recording file hashes
and publishing the checkout. The model weights remain managed by Modly's UI.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess


_SAM3_MPS_SCRIPT_SHA256 = "eed10afa15c2c45584eafab6124e3beda21e6bb5180e15e4a0b2883ea41bc4f9"
SAM3_MPS_PATCH_ID = "hairdeck-sam3-mps:" + _SAM3_MPS_SCRIPT_SHA256
SAM3_MPS_FILES = (
    "sam3/model_builder.py",
    "sam3/model/decoder.py",
    "sam3/perflib/fused.py",
    "sam3/model/geometry_encoders.py",
    "sam3/model/sam3_image.py",
)


def apply_sam3_mps(python, hairdeck_source, sam3_staging):
    """Apply and verify HairDeck's MPS patch on an unpublished SAM 3 checkout.

    ``python`` is the target environment's interpreter; keep its path intact so
    symlinked virtual-environment interpreters retain their environment identity.
    The patch script is part of HairDeck@2f954d5cc13185709af45dfa0940d4b9310b838c.
    It edits source files only and imports no inference libraries or checkpoints.
    """
    hairdeck_source = Path(hairdeck_source).resolve()
    sam3_staging = Path(sam3_staging).resolve()
    script = hairdeck_source / "scripts/setup/patch_sam3_mps.py"
    if not script.is_file():
        raise RuntimeError("The pinned HairDeck SAM 3 MPS patch is missing. Run Repair.")
    if hashlib.sha256(script.read_bytes()).hexdigest() != _SAM3_MPS_SCRIPT_SHA256:
        raise RuntimeError("HairDeck's SAM 3 MPS patch checksum does not match the audited source. Run Repair.")
    missing = [name for name in SAM3_MPS_FILES if not (sam3_staging / name).is_file()]
    if missing:
        raise RuntimeError("The staged SAM 3 source is incomplete: " + ", ".join(missing))

    environment = os.environ.copy()
    environment.update(
        HAIRDECK_ROOT=str(sam3_staging),
        HAIRDECK_SAM3_REPO=str(sam3_staging),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for arguments in ([], ["--check"]):
        result = subprocess.run(
            [str(python), str(script), *arguments],
            cwd=hairdeck_source,
            env=environment,
            check=False,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            detail = (result.stdout + "\n" + result.stderr).strip()
            raise RuntimeError("SAM 3 MPS source patch failed; the staged checkout was not accepted.\n" + detail[-6000:])
