# Third-party notices

The Modly adapter files are MIT licensed, copyright 2026 DrHepa. Third-party source is downloaded at setup into `vendor/`; model files are downloaded separately by Modly into the user-configured models directory. They retain their original licenses. The distribution archive does not bundle these source trees or any weights.

| Component | Origin and immutable revision | License and handling |
| --- | --- | --- |
| HairDeck source | [hyz317/HairDeck](https://github.com/hyz317/HairDeck/tree/2f954d5cc13185709af45dfa0940d4b9310b838c) | [Apache-2.0](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/LICENSE); full LICENSE preserved in the setup checkout. |
| HairDeck weights and required data | [hyz317/HairDeck](https://huggingface.co/hyz317/HairDeck/tree/7d2e07c5b4b22fbffa2df58d20b242db035ed69c) | Apache-2.0 according to its model card. Downloaded directly from the publisher. |
| SAM 3 source | [facebookresearch/sam3](https://github.com/facebookresearch/sam3/tree/0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc) | [SAM License](https://github.com/facebookresearch/sam3/blob/0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc/LICENSE); preserve the repository LICENSE. Its package classifier is not a substitute for the actual license. |
| SAM 3 weights | [facebook/sam3](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7) | SAM License and the publisher's gated access terms. UI plan includes LICENSE. |
| DINOv3 source | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) | [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md); full license preserved in checkout. |
| DINOv3 weights | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/ea8dc2863c51be0a264bab82070e3e8836b02d51) | DINOv3 License and gated access terms; UI plan includes LICENSE.md. |
| BiRefNet code/weights | [ZhengPeng7/BiRefNet-matting](https://huggingface.co/ZhengPeng7/BiRefNet-matting/tree/eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9) | MIT per model card and [upstream license](https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE). Its two Python architecture files are loaded only from the pinned UI-managed snapshot. |

HairDeck authors: Yuze He, Yixiang Wei, Wang Zhao, Chuhao Chen, Yanning Zhou, and Yong-Jin Liu. Project: *HairDeck: Animation-Ready Stylized Hair Cards from a Single Image*.

Python packages installed by pip retain their bundled license metadata, including PyTorch, torchvision, NumPy, SciPy, Pillow, trimesh, safetensors, Transformers, timm, Kornia, Triton/triton-windows/triton-rocm, and the other pinned requirements. No training code is executed by setup. No Blender/VRM Add-on distribution is bundled or installed for this GLB node.

The runtime source archives are checksum-verified and retain their original notices. On the MPS installation path, setup modifies five files in the staged SAM 3 checkout using HairDeck's pinned [patch_sam3_mps.py](https://github.com/hyz317/HairDeck/blob/2f954d5cc13185709af45dfa0940d4b9310b838c/scripts/setup/patch_sam3_mps.py). The patch is part of HairDeck's Apache-2.0 source and the modified SAM 3 files remain covered by their original SAM License. The integration records the patch identity and resulting file hashes; it does not represent that checkout as unmodified. CUDA and ROCm keep the unmodified SAM 3 source. HairDeck's bundled Triton import shim is used on MPS under the HairDeck source license.
