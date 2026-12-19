[English](./README.md) | 简体中文

# Depth Anything V2 精度与性能评测报告

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `depth-anything-v2-vits` | 2 | 999.986 / 1.00 ([1](../benchmarks/a1000/depth-anything-v2-vits-part1-a1000/performance.md) [2](../benchmarks/a1000/depth-anything-v2-vits-part2-a1000/performance.md)) | 540.661 / 1.85 ([1](../benchmarks/c1200/depth-anything-v2-vits-part1-c1200/performance.md) [2](../benchmarks/c1200/depth-anything-v2-vits-part2-c1200/performance.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

> 以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

## 1. 精度评测（DA-2K 留出集）

在 **160 张严格独立留出的 DA-2K 图像（305 组相对深度点对，覆盖 8 类场景各 20 张）** 上评测，与 200 张校准集完全隔离。

| 指标 | 浮点 ONNX | 串联量化 ONNX (`part1+part2`) | 变化 |
|---|---:|---:|---:|
| **DA-2K 成对相对深度准确率** | 96.07% | **96.07%** | **0.00%** |
| **余弦相似度（vs 浮点）** | 1.0000 | **0.9905** | — |
| **Pearson 相关系数 ($r$)** | 1.0000 | **0.9813** | — |
| **Spearman 秩相关系数 ($\rho$)** | 1.0000 | **0.9722** | — |
| **RMSE（vs 浮点）** | 0.0000 | **0.6398** | — |

### 分场景 DA-2K 成对准确率

| 场景类型 | 浮点 ONNX | 串联量化 ONNX |
|---|---:|---:|
| `adverse_style` | 95.12% | 92.68% |
| `aerial` | 97.62% | 97.62% |
| `indoor` | 95.00% | 95.00% |
| `non_real` | 100.00% | 100.00% |
| `object` | 93.55% | 96.77% |
| `outdoor` | 93.33% | 91.11% |
| `transparent_reflective` | 97.06% | 97.06% |
| `underwater` | 97.44% | 100.00% |

## 2. 板端实测性能（`demo01.jpg`，`518×518`）

板端 `libbsnnrt.so.0.13.0` 实测（预热 3 轮后 10 轮 `CLOCK_MONOTONIC` 中位数）：

| 平台 | 预处理 + PatchEmbed (CPU NEON) | Part 1 NPU | Bridge 1→2 | Part 2 NPU | 总 NPU (FPS) | 后处理 | 端到端 (FPS) | 总内存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NX-5000-D016-M** | 19.43 ms | 262.55 ms (3.81 FPS) | 0.69 ms | 277.68 ms (3.60 FPS) | **540.34 ms (1.85 FPS)** | 0.36 ms | **561.07 ms (1.78 FPS)** | 0.20 GB |
| **NX-3000-D008-M** | 91.21 ms | 488.12 ms (2.05 FPS) | 1.42 ms | 518.81 ms (1.93 FPS) | **1006.94 ms (0.99 FPS)** | 1.08 ms | **1100.57 ms (0.91 FPS)** | 0.22 GB |

使用 `bsnn_sample_internal` 分别测试各段，每段运行 5 次。
- **NX-5000-D016-M**：`part1` `3.82 FPS`（`0.10 GB`），`part2` `3.62 FPS`（`0.10 GB`）
- **NX-3000-D008-M**：`part1` `2.72 FPS`（`0.11 GB`），`part2` `2.60 FPS`（`0.11 GB`）
