# Validation report — HairDeck 0.1.0

Date: **2026-12-09**. This report separates executed checks from acceptance work requiring the user's GPU and running Modly installation.

## Result

**Implementation and CPU validation completed. Full CUDA model inference and Modly UI acceptance have not been run.** The distribution must not be presented as hardware-qualified on all target platforms.

### Executed checks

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

**Static/contract checks:** PASS for the strict `build-modly-extension` validator against the packaged source root, using its 0.4.3 `model-sources` profile; zero errors and zero warnings. This baseline covers the fields used here. Independently, the **actual Modly 0.5.2** `model_sources.py` accepted the manifest and full planned HF file lists, including required checks, prefixes and collision validation. Python3.11 syntax parsing passed for all shipped Python files.

**Dependency package evidence:** published wheels were inspected for Windows x64, Linux x64, and Linux ARM64, Python3.11/3.12, for all direct native requirements and the native transitive dependencies resolved in QA. CUDA Torch/torchvision and Linux Triton came from the official PyTorch indexes. The ARM64 torchvision binary contains CUDA kernel/library symbols despite its unsuffixed version. This is package availability evidence, not execution evidence.

**Independent review:** a separate fresh-context review found no blocking extension defect and independently repeated the Python3.12 import/native-CPU checks and BiRefNet meta construction. The host's synchronous cancellation limitation was documented explicitly.

### Executed environment

| Property | Lane 1 | Lane 2 |
| --- | --- | --- |
| OS / architecture | Linux x86_64, glibc2.41 | Linux x86_64, glibc2.41 |
| Interpreter | CPython3.11.18 | CPython3.12.16 |
| Torch | 2.8.0+cpu | 2.8.0+cpu |
| Torchvision | 0.23.0+cpu | 0.23.0+cpu |
| NumPy | 2.3.5 | 2.5.4 |
| CUDA/GPU | Not available | Not available |

The CPython3.11 minor-version ABI was tested, but the exact Modly-distributed Python3.11.9 build and its launcher were not executed here. The interpreter layout and venv support were verified in the current host source.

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
| Actual Modly viewer and downstream workflow round-trip | NOT RUN |
| UI cancellation, worker kill/restart, and unload/reload | NOT RUN |
| GitHub Actions matrix | Not run during local preparation; see [GitHub Actions](https://github.com/DrHepa/modly-hairdeck-extension/actions) for current results. |

The CI workflow runs weight-free CPU import/geometry/contract checks on Windows x64, Linux x64 and Linux ARM64 with both Python versions. It cannot certify GPU support.

## Repeat the local tests

Use the extension environment after Repair, or an isolated CPU QA environment with the declared dependencies. Set the following variables to source checkouts when available:

- `MODLY_TEST_API`: the audited Modly `api` directory. The lifecycle tests then use the real host `BaseGenerator`; without it, they explicitly use a minimal contract fixture.
- `HAIRDECK_TEST_UPSTREAM`: the pinned HairDeck source directory. The default is `vendor/hairdeck` after setup. Without an available upstream checkout and geometry dependencies, the real-export tests report skips.

From the extension root:

```bash
python -m unittest discover -s tests -v
python -m pip check
```

`setup.verify_environment(python, extension_root, require_cuda=False)` runs the weight-free CPU import/native-op checks. The installer itself uses `require_cuda=True` and therefore tests real CUDA before reporting success. Do not use the CPU option to mark a GPU setup as ready.

## First acceptance run on Modly / Spark

1. Install the `hairdeck` folder and run Repair, using the intended Modly Python3.11 or Modly-private Python3.12. Record OS, architecture, GPU, driver, runtime CUDA, and Python version. Check the completed `.setup-state.json` and confirm all native CUDA operations passed.
2. Obtain access to both official gated models and configure the HF read token in Modly. Download through Models. Verify that every source check is present under the node's model directory. Setup/Repair must not create those files.
3. Use a clear character portrait, or the official pinned [HairDeck example 02](https://huggingface.co/hyz317/HairDeck/resolve/7d2e07c5b4b22fbffa2df58d20b242db035ed69c/data/demo_examples/ex02.png). This image is only a suggested smoke input; it was not run through the neural model during development.
4. Run `HairDeck · Image to Hair` with seed0, 50 steps, guidance2, colors and chains enabled, reference head disabled. Accept only if the output contains visible nonempty hair, UV/color attributes, valid card/chain sidecars, and `info.json` with final output paths. Record elapsed time and peak memory from the actual run.
5. Inspect the returned `hair.glb` in Modly and another glTF-capable viewer. Confirm color gradients remain visible. Inspect the chain visualization separately; it must not be mistaken for skinning.
6. Run again with another seed, then with color/chain stages explicitly disabled. Move the workspace and run again. Outputs must go to the active workspace, with no links back to a temporary directory.
7. Cancel a long run, restart, and generate again. Current Modly0.5.2 normally kills the worker after three seconds because its reader is synchronous for the whole `generate()` call. No final result should be presented from the interrupted run. A leftover hidden staging directory is possible after the forced kill.
8. Test missing-weight and failed-stage recovery, then unload/reload. Repeat on each platform/Python lane before calling it qualified.

### Optional direct hardware smoke command

Use the extension's own `venv/bin/python` on Linux or `venv/Scripts/python.exe` on Windows. The script requires the real host API directory and already-downloaded UI model files. Example arguments are positional paths chosen for your installation:

```bash
python tools/smoke.py --modly-api /path/to/Modly/api --model-dir /path/to/models/hairdeck/image-to-hair --image /path/to/character.png --output-dir /path/to/workspace/Workflows
```

It performs one real generation, verifies the output, unloads the model, and writes `smoke-report.json` beside the result. It downloads no weights. A successful direct smoke run still does not replace checking the live Modly installation/download/viewer flow.
