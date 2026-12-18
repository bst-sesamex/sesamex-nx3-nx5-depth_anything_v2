English | [简体中文](./README_cn.md)

# Precompiled Model Packages

See [current performance](../README.md) and [the per-package protocol](../evaluator/README.md). The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

Compiled with **BSTNNX 8.3.1** (`de1720ad`) for **Aura C1200** and **Kalos A1000 (`A1000B0`)**.

## File List

- `c1200/`
  - `depth_anything_v2_vits_patch_embed.bin` (3.0 MB FP32 CPU PatchEmbed weights)
  - `depth-anything-v2-vits-part1-c1200/` (`depth-anything-v2-vits-part1.meta`, `.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.sdag.bin`, `weights.bin`)
  - `depth-anything-v2-vits-part2-c1200/` (`depth-anything-v2-vits-part2.meta`, `.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.sdag.bin`, `weights.bin`)
- `a1000/`
  - `depth_anything_v2_vits_patch_embed.bin` (3.0 MB FP32 CPU PatchEmbed weights)
  - `depth-anything-v2-vits-part1-a1000/` (`depth-anything-v2-vits-part1.meta`, `.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.sdag.bin`, `weights.bin`)
  - `depth-anything-v2-vits-part2-a1000/` (`depth-anything-v2-vits-part2.meta`, `.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.sdag.bin`, `weights.bin`)
