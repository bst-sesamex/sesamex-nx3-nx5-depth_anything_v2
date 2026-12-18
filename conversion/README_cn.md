[English](./README.md) | 简体中文

# Depth Anything V2 模型转换说明（BSTNNX 8.3.1，C1200 & A1000）

本目录包含静态 NPU 友好 ONNX 资产（`assets/depth_anything_v2_vits/`）、3.0 MB FP32 CPU PatchEmbed 权重文件（`depth_anything_v2_vits_patch_embed.bin`）以及 4 份可复现的 BSTNNX 8.3.1 YAML 配置（`configs/c1200/` 与 `configs/a1000/`）。

## 预处理与导出说明

- **输入规格**：`518×518` RGB（`cv2.INTER_CUBIC`），ImageNet 归一化 `(img / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]`。
- **CPU PatchEmbed**：将 `Conv2d(3, 384, k=14, s=14)` + `cls_token` + `pos_embed` 置于 CPU 端以 FP32 执行（加载 `depth_anything_v2_vits_patch_embed.bin`），输出 `x_0 [1, 384, 1, 1370]`。
- **两段式切分**：完整 ViT-S + DPTHead 共 280 个 DAG（超出 256 DAG 上限），因此在 ViT Block 5 后切分为 `part1`（Block 0–5）与 `part2`（Block 6–11 + DPTHead），跨段张量仅为两个 4D 张量：`feat_b2 [1, 384, 37, 37]`（DWH）与 `x_b5 [1, 384, 1, 1370]`（WHD）。
- **量化策略**：`accuracy_level: 2`、`quantization_method: weight_perchannel`、`calibration_method: percentile_0.9999`、`size_limit: 200`（DA-2K 8 类场景各分层采样 25 张共 200 张）、`memory_auto_management: true`、`DSP/EDP/GEMM_int16_priority: true`。Part 2 校准集按 Part 1 编译产出 `.meta` 的输出 scale 进行伪量化生成。

## 复现编译

在 `bsnn_tools:8.3.1` Docker 容器内执行：

```bash
cd conversion

# Aura C1200
bstnnx_run --config configs/c1200/depth_anything_v2_vits_part1_c1200.yaml --extra save_output_level=1
bstnnx_run --config configs/c1200/depth_anything_v2_vits_part2_c1200.yaml --extra save_output_level=1

# Kalos A1000 (A1000B0)
bstnnx_run --config configs/a1000/depth_anything_v2_vits_part1_a1000.yaml --extra save_output_level=1
bstnnx_run --config configs/a1000/depth_anything_v2_vits_part2_a1000.yaml --extra save_output_level=1
```
