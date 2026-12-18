# depth_anything_v2 · `depth-anything-v2-vits-part1-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `depth-anything-v2-vits`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **485.105 ms** (rounds: 486.548, 485.105, 484.769 ms, 3 inferences per round) |
| Equivalent rate | **2.06 FPS** |
| Probe latency | 484.756 ms |
| NPU memory | 107.8 MiB (weights 24.3 MiB, internal 80.5 MiB, I/O 3.0 MiB) |
| Stability | 11 inferences in 5.34 s, 0 failures |
| `depth-anything-v2-vits` (each package once) | **999.986 ms / 1.00 FPS** |
| Model UID | `0xed439e4a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 1370 × 1 × 384 × 1 | INT16 | WHD |
| out 0 | 384 × 37 × 37 × 1 | INT16 | DWH |
| out 1 | 1370 × 1 × 384 × 1 | INT16 | WHD |

## Package

Directory `model/a1000/depth-anything-v2-vits-part1-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `depth-anything-v2-vits-part1.ModelGraph.bin` | 1,068 | `d217ad9956d8ab59a3c658c4356efd54e17986f6420ed0f7bded5be02bd9d620` |
| `depth-anything-v2-vits-part1.ModelGraph.bin.txt` | 18,897 | `d3963e38ac182b0a38a02d08a0dc26a41c0a93525fcb9afdaa3adff4534a5fc2` |
| `depth-anything-v2-vits-part1.meta` | 2,151 | `aa3066cc6085341cfbebb88795e88dcce24e2e8440a443cd04f0655d4eb49916` |
| `depth-anything-v2-vits-part1.sdag.bin` | 417,280 | `38041a74d8e20c2f1ea76038cfad3efe99b03d69f055509f17f8cfd6d8975c81` |
| `weights.bin` | 25,458,560 | `f6f1225eea3c724a5fbd30cc210c77d6c36455b949ee00a710e3c4c2282714f6` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/depth-anything-v2-vits-part1-a1000
```
