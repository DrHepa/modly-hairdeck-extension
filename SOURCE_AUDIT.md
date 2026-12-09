# Source audit

Audit date: **2026-12-09**. All facts below were checked against pinned primary sources. Hardware claims are attributed to upstream; they are not results of testing this extension on those devices.

## Host authority

Modly main: `2adc5fce1be39d7b06dac5e606df5d43ea8334eb`, package version **0.5.2**. Upstream's packaged interpreter is Python **3.11.9**; the user-requested Modly-private target is Python **3.12**.

- [BaseGenerator](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/services/generators/base.py): constructor `(model_dir, outputs_dir)`, lifecycle `load/generate/unload`, `_model` loaded state, Path output, progress and cancellation helpers.
- [Registry](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/services/generator_registry.py) and [worker](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/runner.py): exact injected model directory and per-request output workspace. The worker reads control messages synchronously after `generate()` returns, so ordinary UI cancellation cannot set its event during any part of active generation. [ExtensionProcess](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/services/extension_process.py) escalates to process termination after a three-second grace period. Direct adapter cancellation tests do not establish UI cancellation behavior.
- [Installer](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/extension-install-utils.ts) and [setup caller](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/ipc-handlers.ts): repository-root manifest and one setup JSON object; extension environment is `venv/`.
- [GPU detection](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/gpu-detect.ts): Apple Silicon supplies `accelerator=mps`, `torch_flavor=cpu`; Linux AMD supplies `accelerator=rocm`, `torch_flavor=rocm`, `gfx_target`, and a ROCm index (currently `rocm7.2`). These settings belong to the setup payload; the inference worker detects its own installed backend. The manifest parser has no platform-selection field required by this integration.
- The same GPU detector derives `cudaVersion` from coarse NVIDIA driver-major bands: `driverMajor >= 570` always produces `128`, including newer drivers. The host forwards that estimate as `cuda_version`; it is not an exact CUDA capability ceiling. Version 0.2.1 removes the invalid hint-versus-wheel-version rejection, preserves the ARM64 `cu129` stack, and retains mandatory real-device verification. The host contract regression executes the original `parseNvidiaSmi` body with driver series 570, 575, and 580, then selects the ARM64 lane for Python 3.11 and 3.12.
- The [GitHub installation route](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/ipc-handlers.ts) downloads the repository's current HEAD and runs its setup. Its Repair route only reruns the existing local setup; users need Install from GitHub again to receive a code fix that blocked installation.
- [Setup launcher](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/setup-launcher.ts): rewrites explicit Torch requirements for ROCm, even if an extension supplied a ROCm index. HairDeck writes pinned backend requirements to a file and installs with constraints so the host's default unpinned requirements do not replace the audited pair. `tests/test_host_launcher.py` evaluates the actual host launcher and checks commands emitted by `install_stack()`.
- [Python packaging](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/scripts/download-python-embed.js): full python-build-standalone runtime includes venv and pip on supported platforms.
- [Model sources](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/services/model_sources.py): safe relative destinations, literal prefix filters, all checks required, collision validation and model readiness.
- [Downloader](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/model-downloader.ts) and [HF routes](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/routers/model.py): saved token is propagated to source listing and file downloads. All sources are preflighted before transfer.
- [Settings UI](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/src/areas/settings/components/IntegrationsSection.tsx): HuggingFace Hub access-token setting.

Current examples inspected: official `lightningpixel/modly-hunyuan3d-mini-extension` and `DrHepa/modly-pixal3d-extension` (multi-source/gated dependencies). Their manifests are examples; the pinned host source is the contract authority.

## Code and weights

| Source | Immutable revision |
| --- | --- |
| HairDeck GitHub | `2f954d5cc13185709af45dfa0940d4b9310b838c` |
| HairDeck Hugging Face | `7d2e07c5b4b22fbffa2df58d20b242db035ed69c` |
| SAM 3 GitHub | `0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc` |
| SAM 3 Hugging Face | `3c879f39826c281e95690f02c7821c4de09afae7` |
| DINOv3 GitHub | `6876159a11b4df116f30f667f8c9888617df0751` |
| DINOv3 Hugging Face | `ea8dc2863c51be0a264bab82070e3e8836b02d51` |
| BiRefNet Hugging Face | `eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9` |

Source archive SHA-256 values are stored in `setup.py` and checked before extraction. Model file paths, revisions, filters, and readiness checks are all in `manifest.json`.

### Runtime decisions supported by source

- [Image pipeline](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/infer/image.py): `Pipeline(... chains=True, colors=True)` and `run(... n_samples=1, write=True, batch_variations=False)`. The adapter observes the real stages and selects automatic offload for CUDA/ROCm, disabled offload for MPS.
- [GLB exporter](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/infer/glb.py): UVs and vertex colors, hair-only output, canonical head option, and chain visualization. No GLB skin/animation is generated here.
- [Paths](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/paths.py): environment overrides point every model path to Modly's injected node directory and source paths to the extension's vendor directory.
- [SAM loader](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/prep/sam3_ground.py): explicit local checkpoint and `load_from_HF=False`.
- [DINO loader](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/models/imgmodel.py): local torch.hub source, `pretrained=False`, explicit local safetensors and checkpoint-layout conversion.
- [BiRefNet loader](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/prep/matte.py): local Python files and safetensors, backbone pretraining disabled.
- [Offload](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/infer/memory.py): stage groups, automatic memory decision, and request cleanup.
- [Windows requirements and GPU limits](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/windows.md): Python 3.12/Torch 2.8/cu128, Ampere+, and an 8 GB run with offload.
- [Fast sampler measurements](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/fast-sampler.md): GB10 Torch 2.8/cu129 report with failed Triton compilation and successful eager fallback. This adapter keeps compilation/fast sampling off.
- [Device abstraction](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/dev.py) and [macOS instructions](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/macos.md): MPS device selection, BF16 autocast, synchronization, seeded noise, and the bundled Triton import shim. Modly's worker enables MPS-to-CPU fallback by default; the extension's setup instead disables fallback before Torch imports for its native MPS capability checks. The extension requires native Apple Silicon Python and macOS 14+; it does not offer CPU inference as a device choice.
- [SAM 3 MPS patch](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/scripts/setup/patch_sam3_mps.py): five modified SAM 3 files covering CUDA device assumptions, unsupported MPS operations and empty-prompt handling. `source_patches.py` verifies this script's SHA-256, applies it to the staged pinned SAM 3 checkout, and runs its `--check` path before source publication. No weight downloader is invoked. Patch identity and modified-file hashes are part of source readiness/Repair checks.
- [Memory policy](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/infer/memory.py): the automatic offload decision uses CUDA memory queries. MPS therefore uses `offload='off'` and keeps model groups resident. This is a deliberate adapter setting; MPS peak memory has not been measured here.
- [ROCm instructions](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/rocm.md): upstream's tested gfx1151 route uses a digest-pinned vLLM container, ROCm 7.2.3, a Torch 2.13 development build and rebuilt torchvision. The extension instead uses stable official Torch 2.11/torchvision 0.26 ROCm 7.2 wheels in its native venv. Upstream's recorded results do not qualify that separate package combination.

### Selected model footprint

Sizes below come from the pinned HairDeck MANIFEST and HF repository file metadata; no weights were downloaded during development.

| Model file | Bytes |
| --- | ---: |
| Image DiT | 729,268,136 |
| Color DiT | 734,166,304 |
| Chain DiT | 122,107,892 |
| Card VAE | 32,284,540 |
| SAM 3 | 3,450,062,241 |
| DINOv3 | 1,212,559,808 |
| BiRefNet-matting | 884,878,856 |

These files plus small normalization/head-frame assets total approximately 7.17 GB decimal. This is download/storage size, not peak RAM or VRAM. Sources: [HairDeck model card](https://huggingface.co/hyz317/HairDeck), [pinned MANIFEST](https://huggingface.co/hyz317/HairDeck/resolve/7d2e07c5b4b22fbffa2df58d20b242db035ed69c/MANIFEST.json), [SAM3 metadata](https://huggingface.co/api/models/facebook/sam3), [DINO metadata](https://huggingface.co/api/models/facebook/dinov3-vitl16-pretrain-lvd1689m), [BiRefNet metadata](https://huggingface.co/api/models/ZhengPeng7/BiRefNet-matting).

### Dependency evidence

PyTorch's official [cu128 index](https://download.pytorch.org/whl/cu128/) contains Torch 2.8/torchvision 0.23 Windows and Linux x64 cp311/cp312 wheels. Its [cu129 index](https://download.pytorch.org/whl/cu129/) contains the Linux ARM64 equivalents; the inspected ARM64 torchvision binary contains CUDA NMS and ROIAlign symbols. The [Triton index](https://download.pytorch.org/whl/triton/) contains Linux ARM64 3.4.0 cp311/cp312 wheels. Binary availability/symbols do not replace execution on the target GPU.

The dependency list follows the image path and import graph, including SAM3's eager video-module dependencies and DINO's hub imports. Native operations are checked at setup. NumPy has a separate Python 3.11 pin because the upstream NumPy 2.5 release requires Python 3.12. SAM3 and DINO source are imported directly, as in HairDeck; their training-oriented package dependency lists are not installed over Modly's runtime.

### Added backend package evidence for 0.2.0

The selected backend wheel URLs, hashes, and HIP binary observations are recorded in [docs/backend_wheels.json](docs/backend_wheels.json). The original CUDA/common dependency audit remains in [docs/dependency_wheels.json](docs/dependency_wheels.json).

- Apple Silicon uses the official [Torch 2.8.0](https://pypi.org/project/torch/2.8.0/#files) and [torchvision 0.23.0](https://pypi.org/project/torchvision/0.23.0/#files) macOS ARM64 wheels for CPython 3.11/3.12. These packages contain the MPS backend; no real Triton distribution is installed on macOS.
- Linux x64 ROCm uses the official [rocm7.2 index](https://download.pytorch.org/whl/rocm7.2/): `torch==2.11.0+rocm7.2`, `torchvision==0.26.0+rocm7.2`, and `triton-rocm==3.6.0`. Both CPython 3.11 and CPython 3.12 wheels were identified. The Torch wheel's METADATA explicitly selects `triton-rocm`, rather than the CUDA `triton` package.
- The [PyTorch 2.11 wheel build recipe](https://github.com/pytorch/pytorch/blob/v2.11.0/.ci/docker/manywheel/build.sh) lists `gfx1151` among its ROCm targets. Build-target presence is evidence of package coverage, not successful execution of the full HairDeck pipeline. The installer checks the actual GPU target, HIP, BF16 and native torchvision operations on the user's machine.
- Inspection of the CPython 3.11 Torch ROCm wheel's ZIP directory reports approximately 6.2 GB compressed and 14.2 GB uncompressed for that wheel alone. Its `manylinux_2_28_x86_64` tag requires glibc 2.28 or newer. This is package footprint evidence, not peak memory or a measured complete installation size. The hosted CI uses Torch 2.11 CPU wheels for the ROCm API contract jobs, so those jobs do not certify HIP binary loading or GPU execution.

The expanded CI selects `macos-15` with ARM64 Python for macOS checks; [GitHub's runner documentation](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) identifies that label as Apple Silicon. Its CPU import/geometry tests do not require a virtualized Metal GPU.
