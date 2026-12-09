"""Run one real HairDeck inference with already UI-downloaded model files.

Run with the extension venv's interpreter. This command never downloads models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modly-api", required=True, type=Path, help="Modly's api directory")
    parser.add_argument("--model-dir", required=True, type=Path, help="UI-managed hairdeck/image-to-hair directory")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    if not (args.modly_api / "services/generators/base.py").is_file():
        parser.error("--modly-api must contain services/generators/base.py")
    if not args.image.is_file():
        parser.error("--image must be an existing image")
    extension = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(extension), str(args.modly_api.resolve())]
    from generator import HairDeckGenerator

    generator = HairDeckGenerator(args.model_dir.resolve(), args.output_dir.resolve())
    try:
        result = generator.generate(
            args.image.read_bytes(), {"seed": args.seed, "steps": args.steps},
            progress_cb=lambda pct, text: print(f"[{pct:3d}%] {text}", flush=True),
        )
        import torch
        import torchvision
        from hairdeck_runtime import accelerator_info

        accelerator = accelerator_info(torch)
        report = {
            "status": "PASS",
            "test": "single real inference with colors and chains",
            "environment": {
                "platform": platform.platform(), "architecture": platform.machine(),
                "python": platform.python_version(), "torch": torch.__version__,
                "torchvision": torchvision.__version__, **accelerator,
                "compute_capability": (list(torch.cuda.get_device_capability())
                                       if accelerator["backend"] == "cuda" else None),
            },
            "artifact": str(result),
            "parameters": {"seed": args.seed, "steps": args.steps, "guidance": 2.0,
                           "colors": True, "chains": True},
        }
        report_path = result.parent / "smoke-report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        generator.unload()


if __name__ == "__main__":
    raise SystemExit(main())
