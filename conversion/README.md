English | [简体中文](./README_cn.md)

# Depth Anything V2 Model Conversion (BSTNNX 8.3.1, C1200 & A1000)

This directory contains the static NPU-friendly ONNX assets (`assets/depth_anything_v2_vits/`), the 3.0 MB FP32 CPU PatchEmbed weight table (`depth_anything_v2_vits_patch_embed.bin`), and 4 reproducible BSTNNX 8.3.1 YAML configurations (`configs/c1200/` and `configs/a1000/`).

## Preprocessing & Export Summary

- **Input Resolution**: `518×518` RGB (`cv2.INTER_CUBIC`), ImageNet normalized `(img / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]`.
- **CPU PatchEmbed**: `Conv2d(3, 384, k=14, s=14)` + `cls_token` + `pos_embed` is executed in FP32 on CPU (`depth_anything_v2_vits_patch_embed.bin`) producing `x_0 [1, 384, 1, 1370]`.
- **Two-Stage Split**: Full ViT-S + DPTHead has 280 DAGs (exceeding the 256-DAG limit), so the graph is split cleanly after ViT block 5 into `part1` (blocks 0–5) and `part2` (blocks 6–11 + DPTHead) with two 4D cut tensors (`feat_b2 [1, 384, 37, 37]` DWH, `x_b5 [1, 384, 1, 1370]` WHD).
- **Quantization Policy**: `accuracy_level: 2`, `quantization_method: weight_perchannel`, `calibration_method: percentile_0.9999`, `size_limit: 200` (200 stratified DA-2K images, 25 per scene across all 8 scenes), `memory_auto_management: true`, `DSP/EDP/GEMM_int16_priority: true`. Part 2 uses pseudo-quantized calibration tensors matched to Part 1's `.meta` output scales.

## Reproducing Compilation

Inside the `bsnn_tools:8.3.1` Docker container:

```bash
cd conversion

# Aura C1200
bstnnx_run --config configs/c1200/depth_anything_v2_vits_part1_c1200.yaml --extra save_output_level=1
bstnnx_run --config configs/c1200/depth_anything_v2_vits_part2_c1200.yaml --extra save_output_level=1

# Kalos A1000 (A1000B0)
bstnnx_run --config configs/a1000/depth_anything_v2_vits_part1_a1000.yaml --extra save_output_level=1
bstnnx_run --config configs/a1000/depth_anything_v2_vits_part2_a1000.yaml --extra save_output_level=1
```
