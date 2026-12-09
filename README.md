# HairDeck for Modly

Generate stylized 3D hair cards from a character image in Modly. This is a **model** extension: the Models UI owns every model download, and `setup.py` installs only the Python runtime and pinned source code.

**Version:** 0.2.1. **Integration:** DrHepa. **Audited host:** Modly upstream 0.5.2 at [`2adc5fc`](https://github.com/lightningpixel/modly/commit/2adc5fce1be39d7b06dac5e606df5d43ea8334eb). The adapter uses the image-to-mesh lifecycle and multi-source weight contract already present in Modly 0.4.3. No host patch is required by the implementation.

The extension provides NVIDIA CUDA, Apple Silicon MPS, and Linux AMD ROCm installation paths. CPU contract checks and package evidence are recorded separately from actual GPU inference and installation through a running Modly UI. See [VALIDATION.md](VALIDATION.md) for the exact results and outstanding hardware acceptance work.

## Outputs

`HairDeck · Image to Hair` takes one image and returns one `hair.glb` to Modly. It runs the official image pipeline: SAM 3 and BiRefNet preprocessing, DINOv3 conditioning, Image DiT, Card VAE, the optional color stage, and the optional chain stage.

The result contains individual hair-card components, per-card UV coordinates, and colors along the cards. HairDeck stores these colors in glTF `COLOR_0` vertex attributes, with a PBR material; it does not produce a baked PBR texture atlas. The primary GLB is hair only by default. A parameter can include the grey canonical reference head for alignment.

The same result directory preserves upstream card JSON, latent tokens, chain JSON, diagnostic images, and `info.json`. Chain JSON contains the generated joints and stiffness data.

## Limitations

Upstream's `*_chains.glb` files are visualizations with orange tubes, **not skinned models**. The returned mesh is static. HairDeck's separate VRM/avatar export is not exposed by this extension; that workflow requires Blender and the VRM Add-on. This image-to-GLB node has no Blender, OpenGL context, or FFmpeg dependency.

Coordinates follow HairDeck's canonical head frame: metres, Y up, face toward +Z. This is not an automatic fit to an arbitrary input head mesh.

## Installation

### From the prepared archive

1. Extract the archive. Its extension root is the `hairdeck` folder, with `manifest.json`, `generator.py`, and `setup.py` directly inside it.
2. In Modly, install that local folder. Keep the installed extension ID/directory as `hairdeck`.
3. Use **Repair** for HairDeck in Models to provision its dependencies. Modly's local-folder installation does not itself run setup.
4. Complete the Hugging Face access steps below, then use **Download** on the HairDeck model.

### Install from GitHub

Repository: [DrHepa/modly-hairdeck-extension](https://github.com/DrHepa/modly-hairdeck-extension).

1. Open **Models → Install from GitHub**.
2. Enter `https://github.com/DrHepa/modly-hairdeck-extension`.
3. Allow dependency setup to finish.
4. Download the weights from the HairDeck entry.

An extension update or **Repair** reruns dependency checks. Compatible virtual environments and pinned sources are reused. Changing between Python 3.11 and 3.12 recreates the extension environment; model files remain in Modly's model directory. Dependencies are not vendored into the repository or the source archive.

To receive a code fix from GitHub, use **Install from GitHub** again with the same repository URL. The audited upstream host downloads the current repository and runs its new setup. **Repair alone reruns the already-installed code; it does not fetch the latest repository.**

## Model access and UI-managed downloads

Before pressing Download:

1. Request/accept access to [facebook/sam3](https://huggingface.co/facebook/sam3) and [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) using your own Hugging Face account. Both are gated repositories; approval must be available to that account.
2. Add a read token with access to those repositories in **Settings → Integrations → HuggingFace Hub → Access Token**.
3. Download HairDeck in **Models**. Modly preflights all sources before downloading; an access failure on either gated source can block the whole operation.

The model layout is `models/<extension-id>/<node-id>/`, here `models/hairdeck/image-to-hair/`, under Modly's configured model storage. The manifest declares these four sources with immutable revisions:

| Source | Destination under the node's `model_dir` | Included runtime assets |
| --- | --- | --- |
| `hyz317/HairDeck` | `.` | Image DiT, Card VAE, Color DiT, Chain DiT, matching statistics and canonical head data |
| `facebook/sam3` | `third_party/weights/sam3` | `sam3.pt` and license/readme |
| `facebook/dinov3-vitl16-pretrain-lvd1689m` | `third_party/weights/dinov3` | `model.safetensors` and license/readme |
| `ZhengPeng7/BiRefNet-matting` | `third_party/weights/birefnet_matting` | Safetensors, the two Python model files, and configuration/readme |

Selected weights and supporting data total approximately **7.17 GB decimal / 6.67 GiB**, excluding Python packages and runtime sources. Filters exclude the point-cloud/Dora model, training/evaluation data, demo media, and avatar assets. Exact pins and source evidence are in [SOURCE_AUDIT.md](SOURCE_AUDIT.md).

There is no extension-specific login, hidden `snapshot_download`, first-run model download, or use of a global HF weight cache. At runtime, all models resolve from the injected `model_dir`; Hugging Face and Transformers are set offline. Missing or empty required files stop loading and direct the user back to Models. Repair does not replace a missing-weight download.

## Requirements and compatibility

The release targets **64-bit CPython 3.11 and 3.12**. Setup reads Modly's detected accelerator, probes the actual interpreter ABI, installs a matching pinned stack in the extension's own `venv`, and checks the selected device before recording successful setup.

Windows also requires the **Microsoft Visual C++ 2015–2022 Redistributable (x64)** used by native libraries/Triton, as documented in [HairDeck's Windows prerequisites](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/windows.md). If a native import reports a missing runtime DLL, install that redistributable and run Repair. A full Visual Studio compiler installation is not needed for this wheel-based path.

| System | Python | Backend | Torch / torchvision | Package source |
| --- | --- | --- | --- | --- |
| Windows x64 | 3.11, 3.12 | NVIDIA CUDA | 2.8.0 / 0.23.0 | Official cu128 index |
| Linux x64 | 3.11, 3.12 | NVIDIA CUDA | 2.8.0 / 0.23.0 | Official cu128 index |
| Linux ARM64 / DGX Spark GB10 | 3.11, 3.12 | NVIDIA CUDA | 2.8.0 / 0.23.0 | Official cu129 index |
| macOS 14+ Apple Silicon ARM64 | 3.11, 3.12 | Apple MPS | 2.8.0 / 0.23.0 | Native macOS wheels from PyPI |
| Linux x64 | 3.11, 3.12 | AMD ROCm | 2.11.0+rocm7.2 / 0.26.0+rocm7.2 | Official rocm7.2 index |

Every row is an implemented installation path. The current [Actions results](https://github.com/DrHepa/modly-hairdeck-extension/actions) show its CPU contract coverage; real GPU inference and live UI acceptance remain separate checks.

### NVIDIA CUDA

NVIDIA GPUs need **Ampere or newer, native BF16, and compute capability 8.0+**. RTX 20-series GPUs such as RTX 2070 Super are not supported by this adapter. Use a sufficiently recent NVIDIA driver for the selected CUDA runtime; the driver-reported CUDA version is not treated as an installed CUDA toolkit.

Modly's setup log can show `accelerator=cuda sm=121 cuda=128` on DGX Spark even with a newer driver: the audited host maps every NVIDIA driver major of 570 or higher to `128`. This is a coarse host hint, not an exact driver limit. From 0.2.1, setup records it as `host_cuda_hint`, selects the audited ARM64 `cu129` wheels, and determines compatibility through actual CUDA initialization, BF16/attention, and native torchvision operations before reporting success. This does not guarantee that every older driver can run the selected runtime.

Torchvision's official ARM64 CUDA wheel is versioned `0.23.0` without a `+cu129` suffix; setup selects it from the CUDA index and verifies its native operations. Triton is pinned to 3.4.0 on Linux and `triton-windows` to 3.4.0.post21 on Windows. The installer uses native wheels rather than asking users to compile HairDeck kernels.

### Apple Silicon / MPS

Use native ARM64 Python on **macOS 14 or newer**, with an available MPS device and working BF16 operations. Intel Macs and Python running under Rosetta are outside this installation path. Modly reports MPS with `torch_flavor=cpu`; setup handles that as the native macOS wheel selection, not as CPU inference.

During setup, the extension applies HairDeck's pinned [SAM 3 MPS compatibility patch](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/scripts/setup/patch_sam3_mps.py) to the staged SAM 3 source and runs the script's verification. The patch adapts CUDA assumptions and unsupported MPS operations in five source files. Repair verifies the patch identity and the resulting file hashes. This step edits source only; it does not fetch models.

MPS uses HairDeck's bundled Triton import shim and does not install a CUDA/ROCm Triton package. Modly enables PyTorch's MPS-to-CPU fallback for its worker by default; the extension's setup checks native MPS operations with that fallback disabled so an unavailable Metal operation cannot pass as a GPU check. **Model offload is disabled on MPS** because upstream's offload decision uses CUDA memory APIs. Model groups therefore stay resident, and the extension's peak unified-memory requirement has not been measured. See the [upstream macOS notes](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/macos.md).

### AMD ROCm on Linux

Use Linux x64 with **glibc 2.28 or newer**, a supported AMD GPU, a working amdgpu/KFD driver, and permission to access `/dev/kfd` and the relevant `/dev/dri` devices. System GPU drivers and device permissions must already be configured. Setup installs Torch **2.11.0+rocm7.2**, torchvision **0.26.0+rocm7.2**, and **triton-rocm 3.6.0** from the official ROCm package source; it verifies HIP, native BF16, the GPU target, NMS, ROIAlign, and deformable convolution before reporting success.

The [PyTorch 2.11 ROCm build configuration](https://github.com/pytorch/pytorch/blob/v2.11.0/.ci/docker/manywheel/build.sh) includes `gfx1151` (Strix Halo / Radeon 8060S). That establishes build-target coverage, not a measured HairDeck inference result on that GPU. Other GPUs also need support in the installed ROCm stack and must pass the device checks.

HairDeck's [upstream ROCm example](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/rocm.md) uses a separate, target-specific Docker environment with a development Torch build and rebuilt torchvision. This extension uses stable official wheels in Modly's native extension environment. It does not import the Docker environment or claim that upstream's benchmark results qualify this different stack. Blender and Mesa rebuilds from that example are not needed by this image-to-GLB node.

The ROCm Torch wheel alone is approximately **6.2 GB to download and 14.2 GB uncompressed**, before torchvision, Triton, the remaining dependencies, and model files. Allow space for both pip's download cache and the installed environment. The exact complete runtime footprint depends on the selected Python and packages.

Torch and Triton requirements are selected per backend and constrained during installation. In particular, ROCm uses its own `triton-rocm` provider instead of the CUDA `triton` package. The installer also preserves its exact Torch pair when invoked through Modly's compatibility launcher.

### Memory and excluded platforms

macOS Intel, Windows ARM64, Windows AMD/ROCm, Linux ARM64 ROCm, and CPU inference are not supported. An unsupported accelerator or ABI produces an actionable error.

Automatic model offload is enabled on CUDA and ROCm. It can transfer preprocessing/generation model groups between CPU and GPU when memory is limited. Upstream documents an 8 GB RTX 3070 Ti run with offload; 12 GB is a more comfortable NVIDIA starting point, not a guarantee for every image/workload. The extension's peak GPU memory use has not been measured here. DGX Spark uses its unified memory under the same runtime policy; MPS keeps model offload disabled as explained above. No cross-device timing claim is made.

Compilation and the fast sampler are disabled by default. This preserves the released sampler path and avoids the Triton compilation failure reported upstream for GB10. No xFormers or FlashAttention build is needed for this pipeline.

## Parameters

| Parameter | Default | Behavior |
| --- | --- | --- |
| Seed | `0` | Reproducible starting seed on the same runtime. `-1` chooses a new seed, saved in the result. Cross-platform bitwise equality is not promised. |
| Sampling steps | `50` | Euler sampling steps, range 1–100. |
| Guidance strength | `2.0` | Image conditioning strength, range 0–10. |
| Predict card colors | Enabled | Runs the color model. Disabled uses the upstream single hair-color estimate. |
| Generate spring-chain data | Enabled | Runs Chain DiT and saves chain JSON plus visualization GLBs. It does not rig the primary GLB. |
| Include reference head | Hair only | Optionally returns the hair plus the canonical grey head. |

The adapter always returns one variation per node execution. Use another seed or another workflow execution for alternatives. All required components are downloaded and validated together, even if a run disables colors or chains.

## Usage

Connect an image input to **HairDeck · Image to Hair** in a workflow and run the node. Its mesh output can be opened in Modly's viewer or passed to a downstream mesh process.

Start with a clear character portrait with the hair and face visible, preferably a stylized/anime character matching the model's intended domain. RGBA transparency is preserved; do not flatten a useful alpha channel before the node. Upstream applies its own head crop and limits the longest input side to 4096 pixels.

## Output integrity and failure recovery

Each run uses a unique temporary directory inside the **current** output workspace. The adapter verifies the GLB 2.0 container, nonempty finite geometry, triangle indices, per-card UVs, and vertex colors before committing the completed result directory. `info.json` is updated so its file references point to the committed directory, not the temporary one. Changing Modly's workspace between runs is supported.

Progress reports correspond to real pipeline stages. The adapter checks a supplied cancellation event between stages and before committing outputs; its direct cancellation tests verify cleanup. In the audited Modly 0.5.2 runner, incoming control messages are read sequentially, so a UI cancellation cannot set that event while `generate()` is running, even between Python stages. The host normally terminates the worker after its three-second grace period. A hard termination bypasses Python cleanup and may leave a hidden `.hairdeck-*` temporary directory; it is not a successful output. GPU/UI cancellation and restart have not been tested here.

The official pipeline can continue after color/chain failures. This adapter instead reports a failure when a requested color or chain stage fails. It unloads the failed pipeline so Modly can initialize it again. Successful hair-only mode is still available by explicitly disabling the corresponding optional stage.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| 401/403 or gated-repository error while downloading | Confirm approval for both official Meta repositories and that the configured read token belongs to that account and can access gated repositories. |
| Missing or empty model files | Resume/retry the model download in Models. Setup and Repair intentionally do not fetch weights. |
| Missing `sam3`, `triton`, `dinov3`, or source checkout | Run Repair. It obtains pinned sources and checks all required imports. |
| Windows DLL load failure / WinError126 | Check the NVIDIA driver and install the Microsoft Visual C++ 2015–2022 Redistributable x64, then run Repair. |
| `cuda=128` followed by `requires CUDA 12.9 capability` on Spark | This was a false rejection in versions through 0.2.0. Install from GitHub again with the same repository URL to receive 0.2.1 or later. Repair alone cannot update the old setup. The corrected installer checks the actual GPU; this log alone does not establish that the driver needs updating. |
| CUDA unavailable, `torchvision::nms`, ROIAlign, or deformable convolution error | Update the NVIDIA driver and run Repair. Setup verifies all three operations on CUDA and fails on an incompatible Torch/torchvision pair. |
| ROCm/HIP unavailable or native GPU operation fails | Confirm the AMD GPU/driver pairing, KFD/render-node permissions, and the reported `gfx` target. Run Repair with Modly's detected ROCm backend. Setup must pass the HIP kernel checks before use. |
| MPS unavailable or BF16 check fails | Use macOS 14+ and native Apple Silicon Python. Confirm the OS exposes MPS and run Repair. Intel/Rosetta and CPU inference are not supported. |
| SAM 3 MPS patch missing or altered | Run Repair to restore the pinned source, apply the upstream patch, and verify its recorded hashes. |
| Unsupported BF16 / pre-Ampere NVIDIA GPU | Use an Ampere-or-newer CUDA GPU. Installing a different driver does not add native BF16 capability to a Turing GPU. |
| CUDA out of memory | Close other GPU workloads, use one image/run, and confirm the log reports automatic offload. Offload reduces simultaneous residency, but cannot make every image fit every GPU. |
| MPS out of memory | Close other memory-heavy applications and use a machine with sufficient unified memory. MPS model offload is disabled; the CUDA/ROCm offload policy is not a supported MPS workaround. |
| No hair/face crop | Use an image with a clearly visible head and hairstyle. The input must be suitable for HairDeck's character-image preprocessing. |
| No usable hair cards | Try a different seed or image. |
| Color or chain model error | Check model download completeness and the log. This is reported as an error rather than silently returning a degraded result. |
| Colors differ in another viewer | The GLB uses vertex colors plus a material. Use a viewer that preserves `COLOR_0`; a texture-only material conversion can lose them. |

## Development and validation

Use `python -m unittest discover -s tests -v` for adapter/setup tests. Heavy weights are not needed. Real exporter checks use the pinned HairDeck source under `vendor/hairdeck`; a configured environment and optional external host source allow additional contract checks. [VALIDATION.md](VALIDATION.md) documents reproducible commands and GPU acceptance steps.

The repository contains no weights, GPU libraries, Blender distribution, or virtual environment. `vendor/` and `venv/` are populated only by setup and are ignored by Git. Setup records its selected ABI, backend, wheel lane, source revisions, and successful import/native-operation checks in `.setup-state.json` after completion.

## Credits

- Modly extension integration: **DrHepa**, MIT wrapper license; see [LICENSE](LICENSE).
- HairDeck: **Yuze He, Yixiang Wei, Wang Zhao, Chuhao Chen, Yanning Zhou, and Yong-Jin Liu**; upstream code and HairDeck checkpoints are Apache-2.0.
- SAM 3 and DINOv3: Meta; their separate model/code licenses remain applicable.
- BiRefNet-matting: ZhengPeng7 and contributors, MIT.
- Host application: **Modly by Lightning Pixel**.

## License

The wrapper is MIT licensed; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This extension does not redistribute gated model weights or grant access to them, and its MIT license does not replace the auxiliary model licenses.
