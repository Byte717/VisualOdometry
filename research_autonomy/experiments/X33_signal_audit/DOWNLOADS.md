# X33 download ledger (cap 3 GB; brief: DINOv2 ≤ 1.5 GB)

| when (EST) | what | source | bytes | sha256 | where | purpose | licence | cleanup |
|---|---|---|---|---|---|---|---|---|
| 2026-12-25 10:18 | DINOv2 ViT-L/14 pretrained weights (`dinov2_vitl14_pretrain.pth`, the file MoGe-2's `init_weights()` loads for backbone `dinov2_vitl14`) | https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth (server Last-Modified 2023-04-13) | 1,217,586,395 | d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428 | `/common/users/$USER/vo/weights/dinov2/` | signal (c), the fine-tuning delta | Apache 2.0: the DINOv2 README says "DINOv2 code and model weights are released under the Apache License 2.0" (read 2026-12-25 from the repository's README and LICENSE; the code headers in MoGe's vendored copy say the same). A direct file link with no form or acceptance step. | kept until X34/X35 no longer need it; then delete (no other user) |

Total downloaded: 1.22 GB of 3 GB.

How MoGe-2's base was identified: the checkpoint's `model_config` names `encoder.backbone = "dinov2_vitl14"` (no registers), and `moge/model/modules/dinov2_encoder.py::init_weights()` loads `hub_loader(pretrained=True)`, whose URL is `_DINOV2_BASE_URL/dinov2_vitl14/dinov2_vitl14_pretrain.pth`. Gate G3 (RULES §7) checks that the weights really are MoGe-2's starting point.
