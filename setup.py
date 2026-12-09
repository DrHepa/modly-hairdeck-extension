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
import ssl
import stat
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import uuid
import zipfile

# Modly uses runpy.run_path() from its launcher, which does not add this
# script's directory to sys.path when the application's cwd is elsewhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from source_patches import SAM3_MPS_FILES, SAM3_MPS_PATCH_ID, apply_sam3_mps


SOURCES = {
    "hairdeck": {
        "repo": "hyz317/HairDeck",
        "commit": "2f954d5cc13185709af45dfa0940d4b9310b838c",
        "sha256": "b8df0f5f14b69058b3f4d7083e0dfe248f67875fac4c0adac31d05cd898ef421",
        "required": ["hairdeck/infer/image.py", "hairdeck/infer/glb.py", "hairdeck/dev.py",
                     "hairdeck/paths.py", "scripts/setup/patch_sam3_mps.py",
                     "hairdeck/vendor/triton/__init__.py", "hairdeck/vendor/triton/language/__init__.py", "LICENSE"],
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
machine=platform.machine(), bits=struct.calcsize('P')*8, macos=platform.mac_ver()[0])))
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
    """Normalize Modly's driver-derived hint, not an exact driver/runtime limit."""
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
    if (system, arch) not in (("win32", "x64"), ("linux", "x64"), ("linux", "arm64"), ("darwin", "arm64")):
        raise RuntimeError(f"No supported HairDeck installation lane for {system}/{arch}.")
    supplied_flavor = str(config.get("torch_flavor") or "").lower()
    accelerator = str(config.get("accelerator") or
                      ("mps" if system == "darwin" else "rocm" if supplied_flavor == "rocm" else "cuda")).lower()
    flavor = supplied_flavor or ("cpu" if accelerator == "mps" else accelerator)
    requested = str(config.get("torch_index_url") or "").rstrip("/")
    if requested:
        url = urllib.parse.urlsplit(requested)
        if url.scheme != "https" or url.username or url.password or url.query or url.fragment:
            raise ValueError("torch_index_url must be an HTTPS index URL without credentials or query parameters.")
    gfx = str(config.get("gfx_target") or "").strip().lower().split(":", 1)[0]
    if gfx and not re.fullmatch(r"gfx[0-9a-f]{3,5}", gfx):
        raise ValueError("gfx_target must be an AMD architecture such as gfx1100 or gfx1151.")
    lane = {"platform": system, "arch": arch, "backend": accelerator,
            "gfx_target": gfx or None, "cuda": None}
    if accelerator == "mps":
        if system != "darwin" or arch != "arm64" or flavor not in ("cpu", "mps"):
            raise RuntimeError("MPS requires Apple Silicon macOS and Modly's CPU wheel flavor.")
        macos = str(abi.get("macos") or "")
        if not macos or not macos.split(".")[0].isdigit() or int(macos.split(".")[0]) < 14:
            raise RuntimeError("HairDeck BF16 on Apple MPS requires macOS 14 or newer.")
        index = "https://pypi.org/simple"
        if requested and requested != index:
            raise RuntimeError("HairDeck MPS uses PyPI's native macOS wheels; clear torch_index_url.")
        lane.update(index=index, torch="2.8.0", torchvision="0.23.0",
                    triton_package=None, triton_version=None, triton_index=None)
        return lane
    if accelerator == "rocm":
        if (system, arch) != ("linux", "x64") or flavor != "rocm":
            raise RuntimeError("HairDeck ROCm requires Linux x64 and torch_flavor=rocm.")
        index = "https://download.pytorch.org/whl/rocm7.2"
        if requested and requested != index:
            raise RuntimeError("HairDeck's audited AMD stack uses ROCm 7.2; clear the Modly ROCm index override or select rocm7.2.")
        lane.update(index=index, torch="2.11.0+rocm7.2", torchvision="0.26.0+rocm7.2",
                    triton_package="triton-rocm", triton_version="3.6.0", triton_index=index)
        return lane
    if accelerator != "cuda" or flavor not in ("cuda", "cu128", "cu129") or system == "darwin":
        raise RuntimeError("HairDeck requires NVIDIA CUDA, Linux AMD ROCm, or Apple Silicon MPS; CPU inference is not enabled.")
    gpu_sm = str(config.get("gpu_sm") or "0").removeprefix("sm_")
    if not gpu_sm.isdigit():
        raise ValueError("gpu_sm must be an integer CUDA compute capability, such as 86 or 121.")
    if 0 < int(gpu_sm) < 80:
        raise RuntimeError("HairDeck uses BF16 and requires NVIDIA Ampere or newer (SM 80+).")
    cuda = "cu129" if arch == "arm64" else "cu128"
    if requested:
        if requested not in ("https://download.pytorch.org/whl/cu128", "https://download.pytorch.org/whl/cu129"):
            raise RuntimeError("HairDeck's audited CUDA lanes use the official PyTorch cu128/cu129 indexes; clear torch_index_url.")
        cuda = requested.rsplit("/", 1)[-1]
        if arch == "arm64" and cuda != "cu129":
            raise RuntimeError("PyTorch 2.8 ARM64 CUDA wheels require the cu129 index.")
    # Modly's driver table reports 128 for every NVIDIA driver major >= 570,
    # including drivers that support newer runtimes. This is a coarse hint,
    # not an upper bound. Real GPU/kernel checks in verify_environment() must
    # pass before setup writes a success record.
    lane.update(cuda=cuda, host_cuda_hint=normalize_cuda(config.get("cuda_version")),
                index=requested or f"https://download.pytorch.org/whl/{cuda}", torch=f"2.8.0+{cuda}",
                # The official ARM64 CUDA torchvision wheel has no +cu129 suffix.
                torchvision="0.23.0" if arch == "arm64" else f"0.23.0+{cuda}",
                triton_package="triton-windows" if system == "win32" else "triton",
                triton_version="3.4.0.post21" if system == "win32" else "3.4.0",
                triton_index="https://pypi.org/simple" if system == "win32" else "https://download.pytorch.org/whl")
    return lane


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


def install_source(vendor, name, *, backend=None, python=None):
    spec = SOURCES[name]
    mps_patch = name == "sam3" and backend == "mps"
    if mps_patch and python is None:
        raise ValueError("Installing the SAM3 MPS patch requires the extension Python interpreter.")
    patch_id = SAM3_MPS_PATCH_ID if mps_patch else None
    required = list(dict.fromkeys([*spec["required"], *(SAM3_MPS_FILES if mps_patch else ())]))
    target = vendor / name
    stamp = target / ".modly-source.json"
    if stamp.is_file():
        try:
            stored = json.loads(stamp.read_text(encoding="utf-8"))
            if not isinstance(stored, dict) or not isinstance(stored.get("required_hashes"), dict):
                raise ValueError("Invalid source installation record.")
            if (stored.get("commit") == spec["commit"] and stored.get("archive_sha256") == spec["sha256"]
                    and stored.get("patch_id") == patch_id and all(
                    (target / file).is_file() and digest(target / file) == stored["required_hashes"].get(file)
                    for file in required)):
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
        context = ssl.create_default_context()
        if python is not None:
            # Embedded/macOS Python may lack default CA roots. Keep system or
            # SSL_CERT_FILE roots, and add certifi from the provisioned venv.
            cafile = run([python, "-c", "import certifi; print(certifi.where())"], capture=True)
            context.load_verify_locations(cafile=cafile)
        with urllib.request.urlopen(request, timeout=60, context=context) as response, archive.open("wb") as output:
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
        if mps_patch:
            apply_sam3_mps(python, vendor / "hairdeck", checkout)
        for file in required:
            if not (checkout / file).is_file() or not (checkout / file).stat().st_size:
                raise RuntimeError(f"{name} source archive is missing {file}.")
        (checkout / ".modly-source.json").write_text(json.dumps({
            "repo": spec["repo"], "commit": spec["commit"], "archive_sha256": spec["sha256"],
            "patch_id": patch_id, "required_hashes": {file: digest(checkout / file) for file in required},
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


TRITON_DISTRIBUTIONS = ("triton", "triton-windows", "pytorch-triton-rocm", "triton-rocm")
TRITON_INVENTORY = """import importlib.metadata as m,json
installed = {}
for name in ('triton', 'triton-windows', 'pytorch-triton-rocm', 'triton-rocm'):
    try: installed[name] = m.version(name)
    except m.PackageNotFoundError: pass
print(json.dumps(installed))
"""


def install_stack(python, ext, lane):
    """Install pinned backend wheels; return constraints for all later pip calls.

    Requirements files keep the exact pins intact under Modly's ROCm pip shim,
    which otherwise substitutes command-line torch/torchvision requirements.
    """
    directory = ext / ".cache" / "setup"
    directory.mkdir(parents=True, exist_ok=True)
    packages = ["torch==" + lane["torch"], "torchvision==" + lane["torchvision"]]
    triton = lane["triton_package"]
    provider = [triton + "==" + lane["triton_version"]] if triton else []
    constraints = directory / "constraints.txt"
    constraints.write_text("\n".join(packages + provider) + "\n", encoding="utf-8")
    stack = directory / "stack.txt"
    stack.write_text("\n".join(packages) + "\n", encoding="utf-8")
    installed = json.loads(run([python, "-c", TRITON_INVENTORY], capture=True))
    conflicting = [name for name in TRITON_DISTRIBUTIONS if name in installed and name != triton]
    if conflicting:
        # These distributions own overlapping triton/ files. If two coexist,
        # reinstall the chosen provider after uninstalling both owners.
        if triton in installed:
            conflicting.append(triton)
        log("Replacing incompatible Triton providers in the extension venv.")
        run([python, "-m", "pip", "uninstall", "-y", *conflicting])
    run([python, "-m", "pip", "install", "--only-binary=:all:",
         "-r", stack, "-c", constraints, "--index-url", lane["index"]])
    if lane["backend"] == "cuda" and lane["arch"] == "arm64":
        # ARM64 CPU and CUDA torchvision both use 0.23.0. Select its CUDA
        # wheel explicitly on Repair even if pip considers it installed.
        vision = directory / "torchvision.txt"
        vision.write_text(packages[1] + "\n", encoding="utf-8")
        run([python, "-m", "pip", "install", "--force-reinstall", "--no-deps", "--only-binary=:all:",
             "-r", vision, "-c", constraints, "--index-url", lane["index"]])
    if provider:
        triton_file = directory / "triton.txt"
        triton_file.write_text(provider[0] + "\n", encoding="utf-8")
        run([python, "-m", "pip", "install", "--only-binary=:all:",
             "-r", triton_file, "-c", constraints, "--index-url", lane["triton_index"]])
    return constraints


VERIFY_CODE = r'''
import importlib, importlib.metadata, importlib.util, json, os, sys
from pathlib import Path
ext = Path(sys.argv[1]).resolve()
backend = sys.argv[2]
lane = json.loads(sys.argv[3])
require_device = backend != "cpu"
if backend == "mps":
    # Modly workers allow MPS fallback; setup must verify native GPU kernels.
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
vendor = ext / "vendor"
sys.path[:0] = [str(ext), *(str(vendor / name) for name in ("hairdeck", "sam3", "dinov3"))]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HAIRDECK_COMPILE="0", HAIRDECK_FAST="0",
                  HAIRDECK_ROOT=str(ext / ".runtime-check"), HAIRDECK_SAM3_REPO=str(vendor / "sam3"),
                  HAIRDECK_DINOV3_REPO=str(vendor / "dinov3"),
                  HAIRDECK_DEVICE="mps" if backend == "mps" else "cuda" if require_device else "cpu")
import torch, torchvision, numpy
from hairdeck_runtime import accelerator_info, prepare_sources
prepare_sources()
info = accelerator_info(torch, expected=backend if require_device else None, require_device=require_device)
if lane:
    for name in ("torch", "torchvision"):
        actual = importlib.metadata.version(name)
        if actual != lane[name]:
            raise RuntimeError(f"Installed {name} {actual} does not match the selected stack {lane[name]}.")
    if info["backend"] != lane["backend"]:
        raise RuntimeError(f"Installed backend {info['backend']} does not match {lane['backend']}.")
    provider = lane["triton_package"]
    for name in ("triton", "triton-windows", "pytorch-triton-rocm", "triton-rocm"):
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name == provider:
                raise RuntimeError(f"Missing the selected Triton provider: {provider}.")
            continue
        if name != provider or version != lane["triton_version"]:
            raise RuntimeError(f"Unexpected Triton distribution {name}=={version}; run Repair.")
    requested_gfx = lane.get("gfx_target")
    if require_device and requested_gfx and requested_gfx != info.get("gfx_target"):
        raise RuntimeError(f"Detected AMD GPU {info.get('gfx_target')} does not match Modly's {requested_gfx}.")
from torchvision.ops import nms, roi_align, deform_conv2d
for name in ("cv2", "scipy.ndimage", "skimage.color", "trimesh", "safetensors.torch", "timm", "transformers",
             "kornia", "psutil", "pycocotools.mask", "triton", "hairdeck.infer.image", "sam3.model_builder"):
    importlib.import_module(name)
spec = importlib.util.spec_from_file_location("_hairdeck_dino_hubcheck", vendor / "dinov3" / "hubconf.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
device = info["device"] if require_device else "cpu"
boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 1., 1.]], device=device)
nms(boxes, torch.tensor([.9, .8], device=device), .5)
roi_align(torch.ones(1, 1, 4, 4, device=device), [boxes], output_size=(2, 2))
x = torch.ones(1, 1, 3, 3, device=device)
w = torch.ones(1, 1, 1, 1, device=device)
actual = deform_conv2d(x, torch.zeros(1, 2, 3, 3, device=device), w)
if not torch.allclose(actual, torch.nn.functional.conv2d(x, w)):
    raise RuntimeError("Native deformable convolution failed the zero-offset equivalence check.")
if require_device:
    with torch.autocast(device, dtype=torch.bfloat16):
        product = torch.ones(8, 8, device=device) @ torch.ones(8, 8, device=device)
        q = torch.ones(1, 2, 8, 16, device=device, dtype=torch.bfloat16)
        attention = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    if any(t.dtype != torch.bfloat16 or not bool(torch.isfinite(t).all()) for t in (product, attention)):
        raise RuntimeError("Native BF16 matrix multiplication / attention returned invalid dtype or values.")
    if device == "mps":
        torch.mps.synchronize()
    else:
        torch.cuda.synchronize()
print(json.dumps(dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__,
                     cuda=torch.version.cuda, hip=torch.version.hip, accelerator=info, tested_device=device,
                     native_ops="PASS", bf16_sdpa="PASS" if require_device else "NOT RUN", upstream_imports="PASS")))
'''


def verify_environment(python, ext, *, require_cuda=True, backend=None, lane=None):
    """Check imports and native ops; require_cuda=False retains weight-free CPU CI.

    The historical flag now controls whether a real accelerator is required.
    Pass backend='cuda', 'rocm' or 'mps' for the selected installation lane.
    """
    selected = (backend or "cuda") if require_cuda else "cpu"
    output = run([python, "-c", VERIFY_CODE, ext, selected, json.dumps(lane or {})], capture=True)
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
    log(f"Installing {lane['platform']}/{lane['arch']}, Python {'.'.join(map(str, abi['version']))}, {lane['backend']}.")
    if lane["backend"] == "cuda":
        log(f"Modly CUDA hint={lane['host_cuda_hint'] or 'unknown'}; using {lane['cuda']} wheels. "
            "Native GPU checks determine compatibility.")
    state = ext / ".setup-state.json"
    state.unlink(missing_ok=True)
    python, backup = ensure_venv(base_python, ext, abi)
    try:
        log("Installing packaging tools and the selected accelerator runtime wheels.")
        run([python, "-m", "pip", "install", "--upgrade", "pip==25.3", "setuptools==80.9.0", "wheel==0.45.1"])
        constraints = install_stack(python, ext, lane)
        log("Installing inference dependencies.")
        # iopath is pure Python but publishes only an sdist; native packages must use wheels.
        run([python, "-m", "pip", "install", "--prefer-binary",
             "--only-binary=numpy,scipy,torch,torchvision,triton,triton-windows,pytorch-triton-rocm,triton-rocm,pillow,opencv-python-headless,pycocotools,safetensors,scikit-image,kornia-rs,tokenizers,psutil",
             "-r", ext / "requirements.txt", "-c", constraints])
        for name in SOURCES:
            install_source(ext / "vendor", name, backend=lane["backend"], python=python)
        log("Checking package consistency, source imports and native GPU kernels (without model weights).")
        run([python, "-m", "pip", "check"])
        verification = verify_environment(python, ext, backend=lane["backend"], lane=lane)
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
