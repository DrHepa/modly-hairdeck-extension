"""Install HairDeck's runtime into Modly's extension venv; never fetch weights.

Called by Modly with one JSON argument. Historical positional arguments are
accepted as well. Source archives contain code and bundled non-model assets.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import uuid
import zipfile


SOURCES = {
    "hairdeck": {
        "repo": "hyz317/HairDeck",
        "commit": "2f954d5cc13185709af45dfa0940d4b9310b838c",
        "sha256": "b8df0f5f14b69058b3f4d7083e0dfe248f67875fac4c0adac31d05cd898ef421",
        "required": ["hairdeck/infer/image.py", "hairdeck/infer/glb.py", "LICENSE"],
    },
    "sam3": {
        "repo": "facebookresearch/sam3",
        "commit": "0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc",
        "sha256": "633e52d111251ccf3c331dd40a4e5615b8b5569f276040ec4b05b90d9d5020b2",
        "required": ["sam3/model_builder.py", "sam3/assets/bpe_simple_vocab_16e6.txt.gz", "LICENSE"],
    },
    "dinov3": {
        "repo": "facebookresearch/dinov3",
        "commit": "6876159a11b4df116f30f667f8c9888617df0751",
        "sha256": "8f3ba3a5e4f017c4ae209cf3052ac3ffae714bc8308d1e541db7c6050294ece2",
        "required": ["hubconf.py", "dinov3/hub/backbones.py", "LICENSE.md"],
    },
}

PROBE = """import json,platform,struct,sys,sysconfig
print(json.dumps(dict(version=list(sys.version_info[:2]), implementation=sys.implementation.name,
cache_tag=sys.implementation.cache_tag, soabi=sysconfig.get_config_var('SOABI'),
debug=bool(sysconfig.get_config_var('Py_DEBUG')), platform=sys.platform,
machine=platform.machine(), bits=struct.calcsize('P')*8)))
"""


def log(message):
    print(f"[HairDeck setup] {message}", flush=True)


def run(args, *, capture=False, env=None):
    result = subprocess.run([str(x) for x in args], check=True, text=True,
                            capture_output=capture, env=env)
    return result.stdout.strip() if capture else None


def parse_args(argv):
    if len(argv) == 1:
        config = json.loads(argv[0])
        if not isinstance(config, dict):
            raise ValueError("Modly's setup argument must be a JSON object.")
    elif len(argv) >= 3 and len(argv) <= 4:
        config = dict(python_exe=argv[0], ext_dir=argv[1], gpu_sm=argv[2],
                      cuda_version=argv[3] if len(argv) == 4 else 0)
    else:
        raise ValueError("Expected one Modly JSON argument, or python_exe ext_dir gpu_sm [cuda_version].")
    for key in ("python_exe", "ext_dir"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"Missing setup setting: {key}")
    return config


def normalize_cuda(value):
    if value in (None, "", 0, "0"):
        return 0
    text = str(value).strip().lower().removeprefix("cu")
    if re.fullmatch(r"\d{2}\.\d", text):
        major, minor = text.split(".")
        return int(major) * 10 + int(minor)
    if re.fullmatch(r"\d{3}", text):
        return int(text)
    raise ValueError(f"Unrecognized CUDA version: {value!r}; expected 128, '12.8' or 'cu128'.")


def normalize_arch(value):
    arch = str(value).lower()
    return {"amd64": "x64", "x86_64": "x64", "x64": "x64",
            "arm64": "arm64", "aarch64": "arm64"}.get(arch, arch)


def select_lane(config, abi):
    if (abi["implementation"] != "cpython" or abi["version"] not in ([3, 11], [3, 12])
            or abi["bits"] != 64 or abi.get("debug")):
        raise RuntimeError("HairDeck requires 64-bit CPython 3.11 (Modly) or 3.12 (Modly-private).")
    system, arch = abi["platform"], normalize_arch(abi["machine"])
    if (system, arch) not in (("win32", "x64"), ("linux", "x64"), ("linux", "arm64")):
        raise RuntimeError(f"No supported HairDeck installation lane for {system}/{arch}.")
    accelerator = str(config.get("accelerator") or "cuda").lower()
    flavor = str(config.get("torch_flavor") or "cuda").lower()
    if accelerator != "cuda" or flavor not in ("cuda", "cu128", "cu129"):
        raise RuntimeError("This extension currently requires NVIDIA CUDA; ROCm, MPS and CPU inference are not supported.")
    gpu_sm = str(config.get("gpu_sm") or "0").removeprefix("sm_")
    if not gpu_sm.isdigit():
        raise ValueError("gpu_sm must be an integer CUDA compute capability, such as 86 or 121.")
    if 0 < int(gpu_sm) < 80:
        raise RuntimeError("HairDeck uses BF16 and requires NVIDIA Ampere or newer (SM 80+).")
    cuda = "cu129" if arch == "arm64" else "cu128"
    requested = str(config.get("torch_index_url") or "").rstrip("/")
    # Consume the host override without accepting a CPU/ROCm index silently.
    if requested:
        url = urllib.parse.urlsplit(requested)
        if url.scheme != "https" or url.username or url.password or url.query or url.fragment:
            raise ValueError("torch_index_url must be an HTTPS index URL without credentials or query parameters.")
        if requested not in ("https://download.pytorch.org/whl/cu128", "https://download.pytorch.org/whl/cu129"):
            raise RuntimeError("HairDeck's audited CUDA lanes use the official PyTorch cu128/cu129 indexes; clear torch_index_url.")
        cuda = requested.rsplit("/", 1)[-1]
        if arch == "arm64" and cuda != "cu129":
            raise RuntimeError("PyTorch 2.8 ARM64 CUDA wheels require the cu129 index.")
    driver_cuda = normalize_cuda(config.get("cuda_version"))
    if driver_cuda and driver_cuda < int(cuda[2:]):
        raise RuntimeError(f"Update the NVIDIA driver: this installation requires CUDA {cuda[2:4]}.{cuda[4:]} capability.")
    return {"platform": system, "arch": arch, "cuda": cuda,
            "index": requested or f"https://download.pytorch.org/whl/{cuda}",
            "torch": f"2.8.0+{cuda}",
            # The official ARM64 CUDA torchvision wheel has no +cu129 suffix.
            "torchvision": "0.23.0" if arch == "arm64" else f"0.23.0+{cuda}"}


def probe(python):
    return json.loads(run([python, "-c", PROBE], capture=True))


def same_abi(first, second):
    return all(first.get(key) == second.get(key) for key in
               ("version", "implementation", "cache_tag", "soabi", "debug", "platform", "bits")) and \
        normalize_arch(first.get("machine")) == normalize_arch(second.get("machine"))


def venv_python(directory, system):
    return directory / ("Scripts/python.exe" if system == "win32" else "bin/python")


def ensure_venv(base_python, ext, abi):
    directory = ext / "venv"
    if directory.is_symlink():
        raise RuntimeError("The extension venv is a symlink; move it aside before using Repair.")
    python = venv_python(directory, abi["platform"])
    if python.is_file():
        try:
            if same_abi(abi, probe(python)):
                log("Reusing the compatible extension venv.")
                return python, None
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    backup = None
    if directory.exists():
        if not (directory / "pyvenv.cfg").is_file():
            raise RuntimeError("extension/venv exists but is not a virtual environment; move it aside before Repair.")
        backup = ext / (".venv-previous-" + uuid.uuid4().hex)
        directory.rename(backup)
    try:
        log("Creating the extension venv with Modly's interpreter.")
        run([base_python, "-m", "venv", directory])
        if not same_abi(abi, probe(python)):
            raise RuntimeError("The new venv ABI does not match Modly's Python.")
        return python, backup
    except Exception:
        if directory.exists():
            shutil.rmtree(directory)
        if backup is not None:
            backup.rename(directory)
        raise


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def extract_source(archive, target, prefix):
    """Extract one fixed source root; never follow archive links or traversal."""
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if sum(item.file_size for item in members) > 1024 * 1024 * 1024:
            raise ValueError("Source archive is unexpectedly large.")
        for item in members:
            name = item.filename.rstrip("/")
            parts = name.split("/")
            # ZipInfo normalizes Windows separators before exposing filename.
            # Reject altered names so validation uses the original archive name.
            if (item.orig_filename != item.filename or not name or "\\" in name
                    or any(part in ("", ".", "..") or ":" in part for part in parts)
                    or parts[0] != prefix or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError(f"Invalid source archive member: {item.orig_filename!r}")
            if len(parts) == 1:
                continue
            destination = target.joinpath(*PurePosixPath(*parts[1:]).parts)
            if item.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.open(item) as src, destination.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def install_source(vendor, name):
    spec = SOURCES[name]
    target = vendor / name
    stamp = target / ".modly-source.json"
    if stamp.is_file():
        try:
            stored = json.loads(stamp.read_text(encoding="utf-8"))
            if not isinstance(stored, dict) or not isinstance(stored.get("required_hashes"), dict):
                raise ValueError("Invalid source installation record.")
            if stored.get("commit") == spec["commit"] and stored.get("archive_sha256") == spec["sha256"] and all(
                    (target / file).is_file() and digest(target / file) == stored["required_hashes"].get(file)
                    for file in spec["required"]):
                log(f"Reusing pinned {name} source.")
                return
        except (OSError, ValueError, KeyError):
            pass
    vendor.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source-", dir=vendor) as temporary:
        staging = Path(temporary)
        archive = staging / "source.zip"
        url = f"https://github.com/{spec['repo']}/archive/{spec['commit']}.zip"
        log(f"Downloading pinned {name} runtime source.")
        request = urllib.request.Request(url, headers={"User-Agent": "Modly-HairDeck/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as output:
            size = 0
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > 512 * 1024 * 1024:
                    raise ValueError("Source archive download is unexpectedly large.")
                output.write(chunk)
        if digest(archive) != spec["sha256"]:
            raise RuntimeError(f"{name} source archive checksum mismatch. No unverified code was installed.")
        checkout = staging / "checkout"
        checkout.mkdir()
        extract_source(archive, checkout, spec["repo"].split("/")[1] + "-" + spec["commit"])
        for file in spec["required"]:
            if not (checkout / file).is_file() or not (checkout / file).stat().st_size:
                raise RuntimeError(f"{name} source archive is missing {file}.")
        (checkout / ".modly-source.json").write_text(json.dumps({
            "repo": spec["repo"], "commit": spec["commit"], "archive_sha256": spec["sha256"],
            "required_hashes": {file: digest(checkout / file) for file in spec["required"]},
        }, indent=2) + "\n", encoding="utf-8")
        previous = staging / "previous"
        if target.exists():
            if target.is_symlink() or not (target / ".modly-source.json").is_file():
                raise RuntimeError(f"Refusing to replace unmanaged source at {target}; move it aside and Repair.")
            target.rename(previous)
        try:
            checkout.rename(target)
        except Exception:
            if previous.exists():
                previous.rename(target)
            raise


VERIFY_CODE = r'''
import importlib, importlib.util, json, os, sys
from pathlib import Path
ext = Path(sys.argv[1])
require_cuda = sys.argv[2] == "cuda"
vendor = ext / "vendor"
sys.path[:0] = [str(vendor / name) for name in ("hairdeck", "sam3", "dinov3")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HAIRDECK_COMPILE="0", HAIRDECK_FAST="0",
                  HAIRDECK_ROOT=str(ext / ".runtime-check"), HAIRDECK_SAM3_REPO=str(vendor / "sam3"),
                  HAIRDECK_DINOV3_REPO=str(vendor / "dinov3"))
import torch, torchvision, numpy
from torchvision.ops import nms, roi_align, deform_conv2d
for name in ("cv2", "scipy.ndimage", "skimage.color", "trimesh", "safetensors.torch", "timm", "transformers",
             "kornia", "psutil", "pycocotools.mask", "triton", "hairdeck.infer.image", "sam3.model_builder"):
    importlib.import_module(name)
spec = importlib.util.spec_from_file_location("_hairdeck_dino_hubcheck", vendor / "dinov3" / "hubconf.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
device = "cuda" if require_cuda else "cpu"
if require_cuda:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA initialization failed. Check the NVIDIA driver and restart Modly before Repair.")
    if torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("HairDeck requires Ampere or newer and native BF16 support.")
boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 1., 1.]], device=device)
nms(boxes, torch.tensor([.9, .8], device=device), .5)
roi_align(torch.ones(1, 1, 4, 4, device=device), [boxes], output_size=(2, 2))
deform_conv2d(torch.ones(1, 1, 3, 3, device=device), torch.zeros(1, 2, 3, 3, device=device),
              torch.ones(1, 1, 1, 1, device=device))
if require_cuda:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.ones(8, 8, device=device) @ torch.ones(8, 8, device=device)
    torch.cuda.synchronize()
print(json.dumps(dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__,
                     cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if require_cuda else None,
                     native_ops="PASS", upstream_imports="PASS")))
'''


def verify_environment(python, ext, *, require_cuda=True):
    # Weight-free import and native kernel checks, executed in the target venv.
    output = run([python, "-c", VERIFY_CODE, ext, "cuda" if require_cuda else "cpu"], capture=True)
    return json.loads(output.splitlines()[-1])


def main(argv=None):
    config = parse_args(sys.argv[1:] if argv is None else argv)
    ext = Path(config["ext_dir"]).expanduser().resolve()
    if not ext.is_dir() or not (ext / "manifest.json").is_file() or not (ext / "requirements.txt").is_file():
        raise RuntimeError("ext_dir must be the HairDeck extension repository root.")
    base_python = Path(config["python_exe"]).expanduser().absolute()
    if not base_python.is_file():
        raise RuntimeError("Modly's python_exe does not exist.")
    abi = probe(base_python)
    lane = select_lane(config, abi)
    log(f"Installing {lane['platform']}/{lane['arch']}, Python {'.'.join(map(str, abi['version']))}, {lane['cuda']}.")
    state = ext / ".setup-state.json"
    state.unlink(missing_ok=True)
    python, backup = ensure_venv(base_python, ext, abi)
    try:
        log("Installing packaging tools and the CUDA runtime wheels.")
        run([python, "-m", "pip", "install", "--upgrade", "pip==25.3", "setuptools==80.9.0", "wheel==0.45.1"])
        run([python, "-m", "pip", "install", "--only-binary=:all:",
             "torch==" + lane["torch"], "torchvision==" + lane["torchvision"], "--index-url", lane["index"]])
        if lane["arch"] == "arm64":
            # ARM64's CPU and CUDA wheels both report 0.23.0. Repair must
            # replace an existing CPU wheel even when pip considers it current.
            # Dependencies were installed normally in the preceding stack step.
            log("Ensuring ARM64 torchvision comes from the CUDA index.")
            run([python, "-m", "pip", "install", "--force-reinstall", "--no-deps", "--only-binary=:all:",
                 "torchvision==" + lane["torchvision"], "--index-url", lane["index"]])
        if lane["platform"] == "linux":
            run([python, "-m", "pip", "install", "--only-binary=:all:", "triton==3.4.0",
                 "--index-url", "https://download.pytorch.org/whl"])
        log("Installing inference dependencies.")
        # iopath is pure Python but publishes only an sdist; native packages must use wheels.
        run([python, "-m", "pip", "install", "--prefer-binary",
             "--only-binary=numpy,scipy,torch,torchvision,triton,triton-windows,pillow,opencv-python-headless,pycocotools,safetensors,scikit-image,kornia-rs,tokenizers,psutil",
             "-r", ext / "requirements.txt"])
        for name in SOURCES:
            install_source(ext / "vendor", name)
        log("Checking package consistency, source imports and CUDA kernels (without model weights).")
        run([python, "-m", "pip", "check"])
        verification = verify_environment(python, ext)
        pending = state.with_suffix(".tmp")
        pending.write_text(json.dumps({"schema": 1, "abi": abi, "lane": lane,
                                       "sources": {key: value["commit"] for key, value in SOURCES.items()},
                                       "verification": verification}, indent=2) + "\n", encoding="utf-8")
        pending.replace(state)
    except Exception:
        if backup is not None:
            shutil.rmtree(ext / "venv")
            backup.rename(ext / "venv")
        raise
    if backup is not None:
        shutil.rmtree(backup)
    log("Dependencies are ready. Download the model weights from Modly > Models.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            # Import/kernel failures should retain their actionable traceback.
            print(error.stderr[-6000:], file=sys.stderr, flush=True)
            if sys.platform == "win32" and any(text in error.stderr.lower() for text in ("dll", "winerror 126")):
                print("[HairDeck setup] Check the NVIDIA driver and the Microsoft Visual C++ "
                      "2015-2022 Redistributable (x64), then run Repair.", file=sys.stderr, flush=True)
        print(f"[HairDeck setup] FAILED: {error}\nCorrect the reported problem, then use Repair in Modly.",
              file=sys.stderr, flush=True)
        sys.exit(1)
