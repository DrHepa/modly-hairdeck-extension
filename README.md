# HairDeck for Modly

Generate stylized 3D hair cards from a character image in Modly. This is a **model** extension: the Models UI owns every model download, and `setup.py` installs only the Python runtime and pinned source code.

**Version:** 0.1.0. **Integration:** DrHepa. **Audited host:** Modly upstream 0.5.2 at [`2adc5fc`](https://github.com/lightningpixel/modly/commit/2adc5fce1be39d7b06dac5e606df5d43ea8334eb). The adapter uses the image-to-mesh lifecycle and multi-source weight contract already present in Modly 0.4.3. No host patch is required by the implementation.

The implementation has CPU-level validation; GPU inference and installation through a running Modly UI still require acceptance testing. See [VALIDATION.md](VALIDATION.md) for the exact results and limits. A prepared CUDA installation lane is not the same as a tested hardware configuration.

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

The release targets **64-bit CPython 3.11 and 3.12**, with an NVIDIA **Ampere or newer GPU, native BF16, and compute capability 8.0+**. This follows the released HairDeck pipeline. RTX 20-series GPUs such as RTX 2070 Super are not supported by this adapter.

Windows also requires the **Microsoft Visual C++ 2015–2022 Redistributable (x64)** used by native libraries/Triton, as documented in [HairDeck's Windows prerequisites](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/windows.md). If a native import reports a missing runtime DLL, install that redistributable and run Repair. A full Visual Studio compiler installation is not needed for this wheel-based path.

| System | Python | Torch / torchvision | CUDA wheel index | Validation status |
| --- | --- | --- | --- | --- |
| Windows x64 | 3.11 | 2.8.0 / 0.23.0 | cu128 | Installation lane implemented; GPU/UI run pending |
| Windows x64 | 3.12 | 2.8.0 / 0.23.0 | cu128 | Installation lane implemented; GPU/UI run pending |
| Linux x64 | 3.11 | 2.8.0 / 0.23.0 | cu128 | CPU dependencies/imports/ops tested; CUDA/UI run pending |
| Linux x64 | 3.12 | 2.8.0 / 0.23.0 | cu128 | CPU dependencies/imports/ops tested; CUDA/UI run pending |
| Linux ARM64 / DGX Spark GB10 | 3.11 | 2.8.0 / 0.23.0 | cu129 | ARM CUDA wheel availability inspected; hardware run pending |
| Linux ARM64 / DGX Spark GB10 | 3.12 | 2.8.0 / 0.23.0 | cu129 | ARM CUDA wheel availability inspected; hardware run pending |

Torchvision's official ARM64 CUDA wheel is versioned `0.23.0` without a `+cu129` suffix; setup selects it from the CUDA index and verifies the native CUDA operations. Setup does not mistake an x64 wheel for an ARM64 build. Triton is pinned for the matching Torch version, with `triton-windows` on Windows. The installer uses native wheels rather than asking users to compile HairDeck kernels.

Use a sufficiently recent NVIDIA driver for the selected CUDA runtime. The driver-reported CUDA version is not treated as an installed CUDA toolkit. An unsupported accelerator or ABI fails clearly instead of falling back to CPU or another stack. ROCm, macOS/MPS, Windows ARM64, and CPU inference are not supported by this adapter version.

**Memory:** automatic model offload is enabled on both Windows and Linux. It can transfer preprocessing/generation model groups between CPU and GPU when memory is limited. Upstream documents an 8 GB RTX 3070 Ti run with offload; 12 GB is a more comfortable starting point, not a guarantee for every image/workload. The extension's GPU memory use has not been measured here. DGX Spark uses its unified memory under the same runtime policy; no timing claim is made for it.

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
| CUDA unavailable, `torchvision::nms`, ROIAlign, or deformable convolution error | Update the NVIDIA driver and run Repair. Setup verifies all three operations on CUDA and fails on an incompatible Torch/torchvision pair. |
| Unsupported BF16 / pre-Ampere GPU | Use an Ampere-or-newer CUDA GPU. Installing a different driver does not add native BF16 capability to a Turing GPU. |
| CUDA out of memory | Close other GPU workloads, use one image/run, and confirm the log reports automatic offload. Offload reduces simultaneous residency, but cannot make every image fit every GPU. |
| No hair/face crop | Use an image with a clearly visible head and hairstyle. The input must be suitable for HairDeck's character-image preprocessing. |
| No usable hair cards | Try a different seed or image. |
| Color or chain model error | Check model download completeness and the log. This is reported as an error rather than silently returning a degraded result. |
| Colors differ in another viewer | The GLB uses vertex colors plus a material. Use a viewer that preserves `COLOR_0`; a texture-only material conversion can lose them. |

## Development and validation

Use `python -m unittest discover -s tests -v` for adapter/setup tests. Heavy weights are not needed. Real exporter checks use the pinned HairDeck source under `vendor/hairdeck`; a configured environment and optional external host source allow additional contract checks. [VALIDATION.md](VALIDATION.md) documents reproducible commands and GPU acceptance steps.

The repository contains no weights, CUDA libraries, Blender distribution, or virtual environment. `vendor/` and `venv/` are populated only by setup and are ignored by Git. Setup records its selected ABI, wheel lane, source revisions, and successful import/native-operation checks in `.setup-state.json` after completion.

## Credits

- Modly extension integration: **DrHepa**, MIT wrapper license; see [LICENSE](LICENSE).
- HairDeck: **Yuze He, Yixiang Wei, Wang Zhao, Chuhao Chen, Yanning Zhou, and Yong-Jin Liu**; upstream code and HairDeck checkpoints are Apache-2.0.
- SAM 3 and DINOv3: Meta; their separate model/code licenses remain applicable.
- BiRefNet-matting: ZhengPeng7 and contributors, MIT.
- Host application: **Modly by Lightning Pixel**.

## License

The wrapper is MIT licensed; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This extension does not redistribute gated model weights or grant access to them, and its MIT license does not replace the auxiliary model licenses.
