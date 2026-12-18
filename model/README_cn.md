[English](./README.md) | 简体中文

# 预编译模型包说明

本版 [统一测速结果](../README_cn.md) 与 [分包计时方法](../evaluator/README_cn.md) 使用同一测试流程。以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

本目录包含使用 **BSTNNX 8.3.1**（`de1720ad`）编译的 **Aura C1200** 与 **Kalos A1000（`A1000B0`）** 预编译模型包。

## 文件清单

- `c1200/`
  - `depth_anything_v2_vits_patch_embed.bin`（3.0 MB FP32 CPU PatchEmbed 权重）
  - `depth-anything-v2-vits-part1-c1200/`（`depth-anything-v2-vits-part1.meta`、`.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.sdag.bin`、`weights.bin`）
  - `depth-anything-v2-vits-part2-c1200/`（`depth-anything-v2-vits-part2.meta`、`.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.sdag.bin`、`weights.bin`）
- `a1000/`
  - `depth_anything_v2_vits_patch_embed.bin`（3.0 MB FP32 CPU PatchEmbed 权重）
  - `depth-anything-v2-vits-part1-a1000/`（`depth-anything-v2-vits-part1.meta`、`.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.sdag.bin`、`weights.bin`）
  - `depth-anything-v2-vits-part2-a1000/`（`depth-anything-v2-vits-part2.meta`、`.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.sdag.bin`、`weights.bin`）
