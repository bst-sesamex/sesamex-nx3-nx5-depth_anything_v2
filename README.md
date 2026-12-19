English | [简体中文](./README_cn.md)

# Depth Anything V2

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

Deployment sample of **Depth Anything V2 (ViT-S, `518×518`)**: model conversion notes, 2-stage precompiled NPU packages, Python (PyBSNN) & C++ (`libbsnnrt`) runtimes, and DA-2K evaluation references.

## Overview

- **Task**: Monocular Relative Depth Estimation
- **Paper**: *Depth Anything V2* (https://arxiv.org/abs/2406.09414)
- **Official Implementation**: DepthAnything/Depth-Anything-V2 (Apache-2.0) — https://github.com/DepthAnything/Depth-Anything-V2
- **Two-Stage NPU Architecture**:
  - **CPU PatchEmbed (`depth_anything_v2_vits_patch_embed.bin`, 3.0 MB)**: ImageNet-normalized `518×518` RGB `14×14` patch projection + `cls_token` + `pos_embed` via multi-threaded ARM64 NEON SGEMM (`19.43 ms` on NX-5000-D016-M, `91.21 ms` on NX-3000-D008-M) → `x_0 [1, 384, 1, 1370]` WHD.
  - **Part 1 (`depth-anything-v2-vits-part1`, NPU)**: DINOv2 ViT-S blocks 0–5 (124/130 tasks, `0.10/0.11 GB`) → `feat_b2 [1, 384, 37, 37]` DWH + `x_b5 [1, 384, 1, 1370]` WHD.
  - **CPU Bridge 1→2**: Zero-transpose `x_b5` `memcpy` + `feat_b2` INT16→INT8 requantization (`0.69 ms` on NX-5000-D016-M, `1.42 ms` on NX-3000-D008-M).
  - **Part 2 (`depth-anything-v2-vits-part2`, NPU)**: DINOv2 ViT-S blocks 6–11 + DPTHead (154 tasks, `0.10/0.11 GB`) → `depth [1, 518, 518]` DWH.
- **Quantization Optimization**:
  - `Attention.forward` uses `chunk(3, -1)` and 4D reshape and transpose operations. The cosine similarity with the PyTorch output is `1.000000`.
  - Split at ViT block 5 stays well under the 256-DAG limit (full model has 280 DAGs), with pseudo-quantized `part2` calibration (`percentile_0.9999`, 200 stratified DA-2K samples, `accuracy_level: 2`, `weight_perchannel`, `memory_auto_management: true`).

## NPU inference benchmark

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `depth-anything-v2-vits` | 2 | 999.986 / 1.00 ([1](benchmarks/a1000/depth-anything-v2-vits-part1-a1000/performance.md) [2](benchmarks/a1000/depth-anything-v2-vits-part2-a1000/performance.md)) | 540.661 / 1.85 ([1](benchmarks/c1200/depth-anything-v2-vits-part1-c1200/performance.md) [2](benchmarks/c1200/depth-anything-v2-vits-part2-c1200/performance.md)) |

Numbered links lead to individual reports. See [test conditions and reproduction commands](./evaluator/README.md).

The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

## Supported Models

| Platform | Model | Input | Float DA-2K Acc | Quant DA-2K Acc | C++ E2E FPS (Med) | Total Mem |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **NX-5000-D016-M** | `depth-anything-v2-vits` | `518×518` | 96.07% | **96.07%** (`0.00%`) | **1.78** (561.07 ms) | 0.20 GB |
| **NX-3000-D008-M** | `depth-anything-v2-vits` | `518×518` | 96.07% | **96.07%** (`0.00%`) | **0.91** (1100.57 ms) | 0.22 GB |

DA-2K Pairwise Relative Depth Accuracy is measured on **160 strictly held-out DA-2K images (305 pairs, 20/scene across all 8 scenes)** disjoint from the 200 calibration images (dense Quant vs. Float: Cosine Similarity `0.9905`, Pearson $r = 0.9813$, Spearman $\rho = 0.9722$). C++ timings are post-warmup medians (`-w 3 -n 10`) on board (`libbsnnrt.so.0.13.0`, `demo01.jpg`).

## Layout

```text
.
├── conversion/                   # NX-5000-D016-M & NX-3000-D008-M YAMLs and static ONNX assets
├── evaluator/                    # DA-2K accuracy and NX-5000-D016-M / NX-3000-D008-M benchmark report
├── model/                        # Precompiled NX-5000-D016-M (c1200/) & NX-3000-D008-M (a1000/) 5-file packages + PatchEmbed bin
├── runtime/prebuild/             # Cross-compiled aarch64 binaries (depth_anything_v2-{c1200,a1000})
├── runtime/python/               # PyBSNN 2-stage Python runtime (auto-detects NX-5000-D016-M / NX-3000-D008-M)
├── runtime/cpp/                  # C++ 2-stage runtime source, build.sh [c1200|a1000], run_demo.sh, bundled usr/ SDK
└── test_data/                    # Input demo01.jpg + on-board NX-5000-D016-M & NX-3000-D008-M depth visualizations
```

## Quick start

Copy the repository to the target board with its directory structure and executable permissions intact. Use `a1000` for NX-3000-D008-M and `c1200` for NX-5000-D016-M. The board needs libbsnnrt 0.13.0. The Python examples also require PyBSNN for the installed image, NumPy and OpenCV. Run each example separately from the repository root on the board.

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

Skip compilation when using the supplied binaries. The launcher selects the package for the detected board.

```bash
(cd runtime/cpp && bash run_demo.sh -w 3 -n 10)
```

### Optional host cross-compilation

From the repository root in the SDK container supplied for the target board, choose one command for that platform.

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

Deploy the resulting binary from `runtime/prebuild/` with the repository, including `model/`, `test_data/` and runtime dependencies. Run the C++ example above on the board.

See [evaluator/README.md](./evaluator/README.md) for full benchmark and accuracy details.
