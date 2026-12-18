# depth_anything_v2 · `depth-anything-v2-vits-part2-c1200`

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
| Latency (median) | **277.867 ms** (rounds: 277.925, 277.867, 277.826 ms, 8 inferences per round) |
| Equivalent rate | **3.60 FPS** |
| Probe latency | 277.828 ms |
| NPU memory | 103.3 MiB (weights 25.3 MiB, internal 72.4 MiB, I/O 5.6 MiB) |
| Stability | 18 inferences in 5.01 s, 0 failures |
| `depth-anything-v2-vits` (each package once) | **540.661 ms / 1.85 FPS** |
| Model UID | `0xd1640264` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 384 × 37 × 37 × 1 | INT8 | DWH |
| in 1 | 1370 × 1 × 384 × 1 | INT16 | WHD |
| out 0 | 1 × 518 × 518 × 1 | UINT8 | DWH |

## Package

Directory `model/c1200/depth-anything-v2-vits-part2-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `depth-anything-v2-vits-part2.ModelGraph.bin` | 1,268 | `4e61566e24d569cc55aad572d1b4b9a714a18202e69ce5ab56779d272173e12f` |
| `depth-anything-v2-vits-part2.ModelGraph.bin.txt` | 22,522 | `0d6c8bc86ceb96b78c805ea2016aa1a909c8896e91008ad2ad678e9fd33880ea` |
| `depth-anything-v2-vits-part2.meta` | 2,137 | `b54d84ca5a39a741cb0e0849f47ee75acb74dca0795c73872e3a039203f957d2` |
| `depth-anything-v2-vits-part2.sdag.bin` | 164,096 | `aafaf129f5228f4c5584cb1064052e2b189ac23f61199a4e1094698fcebda864` |
| `weights.bin` | 26,541,632 | `f9eb4acb92f100a6e118afce93e1d3be58f781543206088f499dc210919ba046` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/depth-anything-v2-vits-part2-c1200
```
