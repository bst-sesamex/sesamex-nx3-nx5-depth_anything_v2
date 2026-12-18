# depth_anything_v2 · `depth-anything-v2-vits-part1-c1200`

NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `depth-anything-v2-vits`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **262.794 ms** (rounds: 262.867, 262.788, 262.794 ms, 8 inferences per round) |
| Equivalent rate | **3.81 FPS** |
| Probe latency | 262.904 ms |
| NPU memory | 97.5 MiB (weights 22.7 MiB, internal 71.8 MiB, I/O 3.0 MiB) |
| Stability | 20 inferences in 5.26 s, 0 failures |
| `depth-anything-v2-vits` (each package once) | **540.661 ms / 1.85 FPS** |
| Model UID | `0x34c28569` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 1370 × 1 × 384 × 1 | INT16 | WHD |
| out 0 | 384 × 37 × 37 × 1 | INT16 | DWH |
| out 1 | 1370 × 1 × 384 × 1 | INT16 | WHD |

## Package

Directory `model/c1200/depth-anything-v2-vits-part1-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `depth-anything-v2-vits-part1.ModelGraph.bin` | 1,020 | `1bad512fa33cf7ed766fb387cf7de9160a8fd6943a032bec940fb4a41ac35186` |
| `depth-anything-v2-vits-part1.ModelGraph.bin.txt` | 18,025 | `9008ffe712f5419e856bdb76a43af8803b5ab9d770dad442986618829d5007a8` |
| `depth-anything-v2-vits-part1.meta` | 2,147 | `a9ec610bc5fef483cc52f82c3e004d68016294273a6c026b03c9dce3d98dda88` |
| `depth-anything-v2-vits-part1.sdag.bin` | 141,568 | `c0f10a77ee0b549aecd5e9a907b95584940500c6a5df61029feb3b26b7e41d46` |
| `weights.bin` | 23,853,824 | `eaf1bf42f885dcd591a8cd8d11c3af8d3120c42057e5349b0d915c1f177f7458` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/depth-anything-v2-vits-part1-c1200
```
