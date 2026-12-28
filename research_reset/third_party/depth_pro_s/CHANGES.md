# depth_pro_s: modified copy of https://github.com/apple/ml-depth-pro at 9e65e4d (Apple sample-code licence, ./LICENSE)

Weights are NOT included (Apple's released weights are research-only and are not used by this copy).  Changes, 2026-12-27:
- package renamed `depth_pro` -> `depth_pro_s` so it can be loaded next to the unmodified release; `utils.py` (image file
  loading, needs pillow_heif) left out.
- vit_factory.py: preset `dinov2s16_128` (DINOv2 ViT-S, 16-pixel patches, 128-pixel crops).  vit.py: num_patches kept in step.
- encoder.py: crop size and merge paddings follow the preset (release values unchanged for 384-pixel crops); optional reuse of
  one ViT for patches and image; optional return of the image ViT's grid.
- encoder.py reshape_feature returns a contiguous tensor (the MPS backward needs it).
- fov.py, depth_pro.py: optionally read the field of view from the image encoder's grid instead of a third ViT; the last
  convolution's kernel follows the grid size.
Drafted by an outside job (GPT-6.2-astra-pro), diff reviewed line by line before it was copied here.
