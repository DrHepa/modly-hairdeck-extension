# Validation report — HairDeck 0.2.1

Date: **2026-12-09**. This report separates executed checks from acceptance work requiring the user's GPU and running Modly installation.

## Result

**CPU validation and hardware qualification are separate.** The original six-job Windows/Linux matrix passed at [`9524f0d`](https://github.com/DrHepa/modly-hairdeck-extension/actions/runs/48273056116). Version 0.2.0 adds Apple Silicon MPS and Linux AMD ROCm installation paths, with the checks described below. Full CUDA, MPS, or ROCm model inference and live Modly UI acceptance have not been run; these paths must not be presented as hardware-qualified.

### 0.2.1: Spark installation regression

The user reported `accelerator=cuda sm=121 cuda=128`, followed by the installer's CUDA 12.9 driver rejection. This was an incorrect comparison against the host's capped estimate, before GPU verification. The original host parser reproduces `128` for driver series 570, 575, and 580; the corrected installer accepts these payloads for both Python versions while preserving the ARM64 `cu129` packages.

- The host-parser regression reproduces the failure with the previous setup and passes with 0.2.1. CI now fetches the pinned `gpu-detect.ts` as well as the actual setup launcher.
- Setup tests cover the reported payload and supported hint encodings. A simulated native-GPU verification failure still propagates and removes any previous success record; successful verification records the host hint separately from the selected runtime.
- The complete 59-test suite passes without skips in the local Python 3.11 and 3.12 CPU environments, using the pinned host and real HairDeck/SAM3 sources.
- These are installer/contract regressions. Real CUDA execution and a complete installation on the user's Spark remain unverified here; the production installer must pass its GPU checks on that machine.

### Executed 0.1.0 baseline

| Check | Python 3.11 | Python 3.12 | Scope |
| --- | --- | --- | --- |
| Install declared inference dependencies in an isolated Linux x64 environment | PASS | PASS | CPU Torch used deliberately; no model weights |
| Dependency consistency (`uv pip check`) | PASS | PASS | All 64 installed packages compatible |
| Real HairDeck/SAM3/DINO module imports | PASS | PASS | Pinned runtime source, offline HF environment |
| Real torchvision NMS, ROIAlign, deformable convolution | PASS | PASS | Native CPU operations |
| Adapter/setup regression suite | PASS, 35 tests | PASS, 35 tests | No skipped tests in the executed runs |
| Real HairDeck synthetic-card GLB export/reload | PASS | PASS | Geometry, triangle indices, per-card UV and `COLOR_0` preserved |
| Actual new standard-library venv creation, reuse, and ABI change | PASS | PASS | 3.11 to 3.12 rebuild; previous environment preserved until success |
| Source ZIP downloads, SHA-256 checks and extraction | PASS | PASS | Three immutable source archives; no weights |
| Local BiRefNet constructor on the meta device | — | PASS | Real architecture/Transformers API, no checkpoint or inference |

The 35-test suite covers runtime/default consistency, input validation, missing/empty/partial weights, local/offline paths, cancellation, failure recovery, unloading, current workspace outputs, atomic finalization, source repair and checksum failure, and selection/rejection of installer lanes. Lifecycle tests use a deliberately simulated pipeline; they do not prove learned inference. The geometry test uses the real pinned upstream exporter and a small synthetic card.

**Static/contract checks:** PASS for the strict `build-modly-extension` validator against the packaged source root, using its 0.4.3 `model-sources` profile; zero errors and zero warnings. This baseline covers the fields used here. Independently, the **actual Modly 0.5.2** `model_sources.py` accepted the manifest and full planned HF file lists, including required checks, prefixes and collision validation. Python 3.11 syntax parsing passed for all shipped Python files.

**Dependency package evidence:** published wheels were inspected for Windows x64, Linux x64, and Linux ARM64, Python 3.11/3.12, for all direct native requirements and the native transitive dependencies resolved in QA. CUDA Torch/torchvision and Linux Triton came from the official PyTorch indexes. The ARM64 torchvision binary contains CUDA kernel/library symbols despite its unsuffixed version. This is package availability evidence, not execution evidence.

**Independent review:** a separate fresh-context review found no blocking extension defect and independently repeated the Python 3.12 import/native-CPU checks and BiRefNet meta construction. The host's synchronous cancellation limitation was documented explicitly.

### Baseline environment

| Property | Lane 1 | Lane 2 |
| --- | --- | --- |
| OS / architecture | Linux x86_64, glibc2.41 | Linux x86_64, glibc2.41 |
| Interpreter | CPython 3.11.18 | CPython 3.12.16 |
| Torch | 2.8.0+cpu | 2.8.0+cpu |
| Torchvision | 0.23.0+cpu | 0.23.0+cpu |
| NumPy | 2.3.5 | 2.5.4 |
| CUDA/GPU | Not available | Not available |

The CPython 3.11 minor-version ABI was tested, but the exact Modly-distributed Python 3.11.9 build was not executed here. The interpreter layout and venv support were verified in the current host source. Version 0.2.0 additionally exercises the actual host launcher's command transformation as described below.

### Version 0.2.0 checks and CI scope

- The expanded **56-test suite passes without skips** locally on Linux x64 with Python 3.11 / Torch 2.8 CPU, Python 3.12 / Torch 2.8 CPU, and Python 3.12 / Torch 2.11 CPU. Backend capability fixtures test routing and rejection behavior; they do not simulate learned GPU inference.
- A separate clean Python 3.12 environment with `torch==2.11.0+cpu`, `torchvision==0.26.0+cpu`, and `triton==3.6.0` passed dependency consistency, the real pinned HairDeck/SAM3/DINO imports, and native CPU NMS, ROIAlign, and deformable convolution checks. All three source archives were downloaded and checksum-verified through the updated installer. No checkpoints were downloaded or loaded.
- Strict manifest validation for version 0.2.0 passed with zero errors and zero warnings.

- `tests/test_host_launcher.py` evaluates the pinned host's actual TypeScript launcher using Node, then passes commands emitted by `install_stack()` through its Python transformations. All three launcher tests passed locally on Python 3.11 and 3.12. The complete launcher is also invoked from an unrelated working directory and reaches setup argument validation. These checks confirm that sibling imports work and the extension's pinned ROCm requirements survive the host's default Torch rewrite; subprocess package installation is captured rather than performed by these tests.
- `tests/test_source_patches.py` runs the real pinned SAM3 MPS patch on temporary source copies, checks the expected file contents and identity, verifies idempotence, and validates explicit offline source paths. These are source-transformation tests; they do not execute Metal kernels or load model weights.
- The workflow defines eight CPU contract jobs: Windows x64, Linux x64, Linux ARM64, and macOS ARM64, each on Python 3.11 and 3.12. The macOS jobs install native macOS Torch 2.8/torchvision 0.23 wheels, apply the SAM3 patch, and verify imports and CPU operations without requiring MPS availability inside the runner VM.
- When a macOS runner exposes a Metal device, an additional step runs the production setup verifier on **MPS with CPU fallback disabled**. It checks BF16 matrix multiplication/SDPA and native NMS, ROIAlign, and deformable convolution, using only small synthetic tensors. A missing Metal device is explicitly reported as NOT RUN; a failed available-device check fails the job. Per-commit results are recorded in Actions. This does not load checkpoints or qualify the full HairDeck pipeline.
- Two additional Linux jobs, labelled **ROCm API contract (CPU)**, use Torch 2.11/torchvision 0.26 CPU wheels and Triton 3.6. They check the Python APIs used by the ROCm path, installer/backend contracts, source imports, and synthetic exports. They do **not** install the HIP Torch binary, load a HIP device, or qualify AMD inference.

The actual HIP Torch wheel is approximately 6.2 GB compressed and 14.2 GB uncompressed before its other dependencies. Repeating that installation on CPU-only hosted runners would consume substantial disk while still leaving GPU kernels untested. Official wheel/metadata/build-target evidence is recorded in [SOURCE_AUDIT.md](SOURCE_AUDIT.md); the production setup checks the actual HIP device and native operations on the target machine. Current per-commit results are available in [GitHub Actions](https://github.com/DrHepa/modly-hairdeck-extension/actions).

### Not run

| Acceptance gate | Status |
| --- | --- |
| Clean Install from GitHub in a running Modly UI | NOT RUN; requires a running Modly installation |
| Local-folder install and Repair through the live UI | NOT RUN |
| Authenticated UI downloads of SAM3/DINO and other weights | NOT RUN; requires the user's approved HF access |
| Real checkpoint construction/loading | NOT RUN |
| Image-to-hair neural inference | NOT RUN |
| Actual CUDA operations and inference on Windows x64 | NOT RUN |
| Actual CUDA operations and inference on Linux x64 | NOT RUN |
| Actual CUDA operations and inference on Spark GB10 ARM64 | NOT RUN |
| Actual HairDeck model inference on Apple Silicon MPS | NOT RUN; the conditional CI primitive check is a separate, weight-free test |
| Actual HIP operations and inference on AMD Linux, including gfx1151 | NOT RUN |
| Actual Modly viewer and downstream workflow round-trip | NOT RUN |
| UI cancellation, worker kill/restart, and unload/reload | NOT RUN |

The CI workflow runs weight-free CPU import/geometry/contract checks and the explicitly labelled MPS primitive check when Metal is available. These checks do not certify full CUDA, MPS, or HIP model inference.

## Repeat the local tests

Use the extension environment after Repair, or an isolated CPU QA environment with the declared dependencies. Set the following variables to source checkouts when available:

- `MODLY_TEST_API`: the audited Modly `api` directory. The lifecycle tests then use the real host `BaseGenerator`; without it, they explicitly use a minimal contract fixture.
- `HAIRDECK_TEST_UPSTREAM`: the pinned HairDeck source directory. The default is `vendor/hairdeck` after setup. Without an available upstream checkout and geometry dependencies, the real-export tests report skips.
- `SAM3_TEST_UPSTREAM`: the pinned SAM3 source directory, defaulting to `vendor/sam3`. MPS patch tests use this source and the pinned HairDeck patch script; no weights are required.

From the extension root:

```bash
python -m unittest discover -s tests -v
python -m pip check
```

`setup.verify_environment(python, extension_root, require_cuda=False)` retains the weight-free CPU import/native-op check interface. The production installer supplies its selected backend and validates the real CUDA, MPS, or HIP device before reporting success. MPS capability checks disable CPU fallback in that verification subprocess. Do not use the CPU option to mark a GPU setup as ready. Launcher contract tests additionally require Node and `electron/main/setup-launcher.ts` in the selected Modly checkout.

## First acceptance run on Modly / target hardware

1. Install the `hairdeck` folder and run Repair, using the intended Modly Python 3.11 or Modly-private Python 3.12. Record OS, architecture, GPU, driver, Python, selected accelerator, and CUDA/HIP runtime where applicable. Check the completed `.setup-state.json` and confirm the backend's required device/native-operation checks passed. On MPS confirm the recorded SAM3 patch and disabled model offload; on ROCm record the actual `gfx` target.
2. Obtain access to both official gated models and configure the HF read token in Modly. Download through Models. Verify that every source check is present under the node's model directory. Setup/Repair must not create those files.
3. Use a clear character portrait, or the official pinned [HairDeck example 02](https://huggingface.co/hyz317/HairDeck/resolve/7d2e07c5b4b22fbffa2df58d20b242db035ed69c/data/demo_examples/ex02.png). This image is only a suggested smoke input; it was not run through the neural model during development.
4. Run `HairDeck · Image to Hair` with seed0, 50 steps, guidance2, colors and chains enabled, reference head disabled. Accept only if the output contains visible nonempty hair, UV/color attributes, valid card/chain sidecars, and `info.json` with final output paths. Record elapsed time and peak memory from the actual run.
5. Inspect the returned `hair.glb` in Modly and another glTF-capable viewer. Confirm color gradients remain visible. Inspect the chain visualization separately; it must not be mistaken for skinning.
6. Run again with another seed, then with color/chain stages explicitly disabled. Move the workspace and run again. Outputs must go to the active workspace, with no links back to a temporary directory.
7. Cancel a long run, restart, and generate again. Current Modly 0.5.2 normally kills the worker after three seconds because its reader is synchronous for the whole `generate()` call. No final result should be presented from the interrupted run. A leftover hidden staging directory is possible after the forced kill.
8. Test missing-weight and failed-stage recovery, then unload/reload. Repeat on each platform/Python lane before calling it qualified.

### Optional direct hardware smoke command

Use the extension's own `venv/bin/python` on Linux/macOS or `venv/Scripts/python.exe` on Windows. The script requires the real host API directory and already-downloaded UI model files. Example arguments are positional paths chosen for your installation:

```bash
python tools/smoke.py --modly-api /path/to/Modly/api --model-dir /path/to/models/hairdeck/image-to-hair --image /path/to/character.png --output-dir /path/to/workspace/Workflows
```

It performs one real generation, verifies the output, unloads the model, and writes `smoke-report.json` beside the result. It downloads no weights. A successful direct smoke run still does not replace checking the live Modly installation/download/viewer flow.
