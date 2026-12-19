English | [简体中文](./README_cn.md)

# Depth Anything V2 Evaluation & Benchmark Report

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `depth-anything-v2-vits` | 2 | 999.986 / 1.00 ([1](../benchmarks/a1000/depth-anything-v2-vits-part1-a1000/performance.md) [2](../benchmarks/a1000/depth-anything-v2-vits-part2-a1000/performance.md)) | 540.661 / 1.85 ([1](../benchmarks/c1200/depth-anything-v2-vits-part1-c1200/performance.md) [2](../benchmarks/c1200/depth-anything-v2-vits-part2-c1200/performance.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

> The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

## 1. Accuracy (DA-2K Held-Out Evaluation)

Evaluated on **160 strictly held-out DA-2K images (305 relative-depth point pairs, 20 images per scene across all 8 scenes)**, completely disjoint from the 200 calibration images.

| Metric | Float ONNX | Chained Quant ONNX (`part1+part2`) | Delta |
|---|---:|---:|---:|
| **DA-2K Pairwise Relative Depth Accuracy** | 96.07% | **96.07%** | **0.00%** |
| **Cosine Similarity (vs. Float)** | 1.0000 | **0.9905** | — |
| **Pearson Correlation ($r$)** | 1.0000 | **0.9813** | — |
| **Spearman Rank Correlation ($\rho$)** | 1.0000 | **0.9722** | — |
| **RMSE (vs. Float)** | 0.0000 | **0.6398** | — |

### Per-Scene DA-2K Pairwise Accuracy

| Scene | Float ONNX | Chained Quant ONNX |
|---|---:|---:|
| `adverse_style` | 95.12% | 92.68% |
| `aerial` | 97.62% | 97.62% |
| `indoor` | 95.00% | 95.00% |
| `non_real` | 100.00% | 100.00% |
| `object` | 93.55% | 96.77% |
| `outdoor` | 93.33% | 91.11% |
| `transparent_reflective` | 97.06% | 97.06% |
| `underwater` | 97.44% | 100.00% |

## 2. On-Board Performance (`demo01.jpg`, `518×518`)

Measured on board with `libbsnnrt.so.0.13.0` (`-w 3 -n 10`, post-warmup median via `CLOCK_MONOTONIC`):

| Platform | Pre + PatchEmbed (CPU NEON) | Part 1 NPU | Bridge 1→2 | Part 2 NPU | Total NPU (FPS) | Postprocess | End-to-End (FPS) | Total Mem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NX-5000-D016-M** | 19.43 ms | 262.55 ms (3.81 FPS) | 0.69 ms | 277.68 ms (3.60 FPS) | **540.34 ms (1.85 FPS)** | 0.36 ms | **561.07 ms (1.78 FPS)** | 0.20 GB |
| **NX-3000-D008-M** | 91.21 ms | 488.12 ms (2.05 FPS) | 1.42 ms | 518.81 ms (1.93 FPS) | **1006.94 ms (0.99 FPS)** | 1.08 ms | **1100.57 ms (0.91 FPS)** | 0.22 GB |

Standalone throughput measured over 5 iterations with `bsnn_sample_internal`:
- **NX-5000-D016-M**: `part1` `3.82 FPS` (`0.10 GB`), `part2` `3.62 FPS` (`0.10 GB`)
- **NX-3000-D008-M**: `part1` `2.72 FPS` (`0.11 GB`), `part2` `2.60 FPS` (`0.11 GB`)
