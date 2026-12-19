[English](./README.md) | 简体中文

# Depth Anything V2 模型说明

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

本目录给出 **Depth Anything V2（ViT-S，`518×518`）** 的端到端部署示例，包含模型转换配置、两段式 NPU 模型包、Python（PyBSNN）与 C++（`libbsnnrt`）运行时以及 DA-2K 评测报告。

## 算法概述

- **任务**：单目相对深度估计（Monocular Relative Depth Estimation）
- **论文**：*Depth Anything V2* (https://arxiv.org/abs/2406.09414)
- **官方实现**：DepthAnything/Depth-Anything-V2 (Apache-2.0) — https://github.com/DepthAnything/Depth-Anything-V2
- **两段式 NPU 流水线架构**：
  - **CPU PatchEmbed（`depth_anything_v2_vits_patch_embed.bin`，3.0 MB）**：完成 `518×518` RGB ImageNet 归一化、`14×14` 分块线性投影（多线程 ARM64 NEON SGEMM，NX-5000-D016-M `19.43 ms`，NX-3000-D008-M `91.21 ms`）及 `cls_token` / `pos_embed` 拼接，输出 `x_0 [1, 384, 1, 1370]`（WHD）。
  - **Part 1（`depth-anything-v2-vits-part1`，NPU）**：DINOv2 ViT-S Block 0–5（124/130 tasks，`0.10/0.11 GB`）→ 输出 `feat_b2 [1, 384, 37, 37]`（DWH）与 `x_b5 [1, 384, 1, 1370]`（WHD）。
  - **CPU Bridge 1→2**：`x_b5` 零转置直接 `memcpy` + `feat_b2` 原位 INT16→INT8 重量化（NX-5000-D016-M `0.69 ms`，NX-3000-D008-M `1.42 ms`）。
  - **Part 2（`depth-anything-v2-vits-part2`，NPU）**：DINOv2 ViT-S Block 6–11 + DPTHead（154 tasks，`0.10/0.11 GB`）→ 输出 `depth [1, 518, 518]`（DWH）。
- **核心量化与图优化**：
  - `Attention.forward` 使用 `chunk(3, -1)` 和四维 reshape/transpose 实现等价计算，与 PyTorch 输出的余弦相似度为 `1.000000`。
  - 在 ViT Block 5 处切分为两段以避开 256 DAG 上限（整图 280 DAG），并基于 Part 1 导出 `.meta` 对 Part 2 进行伪量化校准（`percentile_0.9999`，200 张 DA-2K 分层校准集，`accuracy_level: 2`、`weight_perchannel`、`memory_auto_management: true`）。

## NPU 推理基准

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `depth-anything-v2-vits` | 2 | 999.986 / 1.00 ([1](benchmarks/a1000/depth-anything-v2-vits-part1-a1000/performance.md) [2](benchmarks/a1000/depth-anything-v2-vits-part2-a1000/performance.md)) | 540.661 / 1.85 ([1](benchmarks/c1200/depth-anything-v2-vits-part1-c1200/performance.md) [2](benchmarks/c1200/depth-anything-v2-vits-part2-c1200/performance.md)) |

数字链接为逐包报告。详见 [测试环境和复测命令](./evaluator/README_cn.md)。

以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

## 支持的模型

| 平台 | 模型 | 输入尺寸 | 浮点 DA-2K 精度 | 量化 DA-2K 精度 | C++ 端到端 FPS (中位数) | 总内存 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **NX-5000-D016-M** | `depth-anything-v2-vits` | `518×518` | 96.07% | **96.07%** (`0.00%`) | **1.78** (561.07 ms) | 0.20 GB |
| **NX-3000-D008-M** | `depth-anything-v2-vits` | `518×518` | 96.07% | **96.07%** (`0.00%`) | **0.91** (1100.57 ms) | 0.22 GB |

DA-2K 相对深度成对准确率在 **160 张严格独立留出的 DA-2K 图像（305 组标注点对，覆盖全部 8 类场景各 20 张）** 上实测（稠密输出对比：余弦相似度 `0.9905`、Pearson $r = 0.9813$、Spearman $\rho = 0.9722$）。C++ 耗时为板端预热 3 轮后 10 轮单调时钟中位数（`libbsnnrt.so.0.13.0`，`demo01.jpg`）。

## 目录结构

```text
.
├── conversion/                   # NX-5000-D016-M & NX-3000-D008-M YAML 配置与静态 ONNX 资产
├── evaluator/                    # DA-2K 精度评测与 NX-5000-D016-M / NX-3000-D008-M 板端性能报告
├── model/                        # NX-5000-D016-M (c1200/) 与 NX-3000-D008-M (a1000/) 预编译五件套模型包及 PatchEmbed 权重
├── runtime/prebuild/             # 交叉编译 aarch64 可执行文件 (depth_anything_v2-{c1200,a1000})
├── runtime/python/               # PyBSNN 两段式 Python 推理示例（自动识别 NX-5000-D016-M / NX-3000-D008-M）
├── runtime/cpp/                  # C++ 推理源码、build.sh [c1200|a1000]、run_demo.sh 与内置 usr/ SDK
└── test_data/                    # 输入测试图 demo01.jpg 及 NX-5000-D016-M / NX-3000-D008-M 板端深度可视化结果图
```

## 快速开始

将完整仓库复制到目标板并保留目录结构和执行权限。NX-3000-D008-M 使用 `a1000`，NX-5000-D016-M 使用 `c1200`。板端需安装 libbsnnrt 0.13.0。Python 示例还需要与系统镜像匹配的 PyBSNN、NumPy 和 OpenCV。以下命令在板端仓库根目录分别执行，任选所需示例。

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

使用随附的预编译程序即可跳过编译。启动脚本根据板卡选择模型。

```bash
(cd runtime/cpp && bash run_demo.sh -w 3 -n 10)
```

### 可选的主机交叉编译

在目标板配套的 SDK 容器内，从仓库根目录选择对应平台的一条命令。

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

将生成的 `runtime/prebuild/` 中对应平台的程序随仓库部署到板端，保留 `model/`、`test_data/` 和运行时依赖，再执行上面的 C++ 示例。

详细评测与基准数据见 [evaluator/README_cn.md](./evaluator/README_cn.md)。
