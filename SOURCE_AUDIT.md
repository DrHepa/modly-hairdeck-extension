# Source audit

Audit date: **2026-12-09**. All facts below were checked against pinned primary sources. Hardware claims are attributed to upstream; they are not results of testing this extension on those devices.

## Host authority

Modly main: `2adc5fce1be39d7b06dac5e606df5d43ea8334eb`, package version **0.5.2**. Upstream's packaged interpreter is Python **3.11.9**; the user-requested Modly-private target is Python **3.12**.

- [BaseGenerator](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/services/generators/base.py): constructor `(model_dir, outputs_dir)`, lifecycle `load/generate/unload`, `_model` loaded state, Path output, progress and cancellation helpers.
- [Registry](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/services/generator_registry.py) and [worker](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/runner.py): exact injected model directory and per-request output workspace. The worker reads control messages synchronously after `generate()` returns, so ordinary UI cancellation cannot set its event during any part of active generation. [ExtensionProcess](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/api/services/extension_process.py) escalates to process termination after a three-second grace period. Direct adapter cancellation tests do not establish UI cancellation behavior.
- [Installer](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/extension-install-utils.ts) and [setup caller](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/ipc-handlers.ts): repository-root manifest and one setup JSON object; extension environment is `venv/`.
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

- [Image pipeline](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/infer/image.py): `Pipeline(... offload='auto', chains=True, colors=True)` and `run(... n_samples=1, write=True, batch_variations=False)`. The adapter uses this pipeline unchanged and observes its real stages.
- [GLB exporter](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/infer/glb.py): UVs and vertex colors, hair-only output, canonical head option, and chain visualization. No GLB skin/animation is generated here.
- [Paths](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/paths.py): environment overrides point every model path to Modly's injected node directory and source paths to the extension's vendor directory.
- [SAM loader](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/prep/sam3_ground.py): explicit local checkpoint and `load_from_HF=False`.
- [DINO loader](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/models/imgmodel.py): local torch.hub source, `pretrained=False`, explicit local safetensors and checkpoint-layout conversion.
- [BiRefNet loader](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/prep/matte.py): local Python files and safetensors, backbone pretraining disabled.
- [Offload](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/hairdeck/infer/memory.py): stage groups, automatic memory decision, and request cleanup.
- [Windows requirements and GPU limits](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/windows.md): Python3.12/Torch2.8/cu128, Ampere+, and an 8 GB run with offload.
- [Fast sampler measurements](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/docs/fast-sampler.md): GB10 Torch2.8/cu129 report with failed Triton compilation and successful eager fallback. This adapter keeps compilation/fast sampling off.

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

PyTorch's official [cu128 index](https://download.pytorch.org/whl/cu128/) contains Torch2.8/torchvision0.23 Windows and Linux x64 cp311/cp312 wheels. Its [cu129 index](https://download.pytorch.org/whl/cu129/) contains the Linux ARM64 equivalents; the inspected ARM64 torchvision binary contains CUDA NMS and ROIAlign symbols. The [Triton index](https://download.pytorch.org/whl/triton/) contains Linux ARM64 3.4.0 cp311/cp312 wheels. Binary availability/symbols do not replace execution on the target GPU.

The dependency list follows the image path and import graph, including SAM3's eager video-module dependencies and DINO's hub imports. Native operations are checked at setup. NumPy has a separate Python3.11 pin because the upstream NumPy2.5 release requires Python3.12. SAM3 and DINO source are imported directly, as in HairDeck; their training-oriented package dependency lists are not installed over Modly's runtime.
