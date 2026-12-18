# depth_anything_v2 · `depth-anything-v2-vits-part2-a1000`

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
| Latency (median) | **514.881 ms** (rounds: 514.866, 514.881, 514.905 ms, 3 inferences per round) |
| Equivalent rate | **1.94 FPS** |
| Probe latency | 514.870 ms |
| NPU memory | 114.6 MiB (weights 26.8 MiB, internal 82.2 MiB, I/O 5.6 MiB) |
| Stability | 10 inferences in 5.16 s, 0 failures |
| `depth-anything-v2-vits` (each package once) | **999.986 ms / 1.00 FPS** |
| Model UID | `0x763f36e5` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 384 × 37 × 37 × 1 | INT8 | DWH |
| in 1 | 1370 × 1 × 384 × 1 | INT16 | WHD |
| out 0 | 1 × 518 × 518 × 1 | UINT8 | DWH |

## Package

Directory `model/a1000/depth-anything-v2-vits-part2-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `depth-anything-v2-vits-part2.ModelGraph.bin` | 1,316 | `d25429ef191bcddca13469b8509e9d846bab08eaedfd3330495ccc1475bad263` |
| `depth-anything-v2-vits-part2.ModelGraph.bin.txt` | 23,392 | `df8b04e65e567ddd5d37e761ebe080f97eadb727e0fd13c0277d1b77bbdcc1da` |
| `depth-anything-v2-vits-part2.meta` | 2,140 | `1a3bbcf84ddda454b9924297b18e2097888fb37ab3a502610aa833f105328a5f` |
| `depth-anything-v2-vits-part2.sdag.bin` | 440,064 | `825f681a1e824d618b8565f15ab0f0c7d6e8f7d081e46036f95cd6d181483791` |
| `weights.bin` | 28,146,368 | `9854d7435b3e78c0fdc6572a2ff71ded2fa4d13a038b50356340503ead47066d` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/depth-anything-v2-vits-part2-a1000
```
