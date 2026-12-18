#!/usr/bin/env python3
"""Depth-Anything-V2 (ViT-S, 518x518) PyBSNN demo for Black Sesame Aura (C1200) & Kalos (A1000).

Pipeline:
  1. CPU PatchEmbed + cls_token + pos_embed (3.0 MB FP32 weights -> x_0 [1, 384, 1, 1370] WHD)
  2. NPU Part 1 (ViT blocks 0..5 -> feat_b2 [1, 384, 37, 37] DWH + x_b5 [1, 384, 1, 1370] WHD)
  3. NPU Part 2 (ViT blocks 6..11 + DPTHead -> depth [1, 518, 518] DWH)
"""

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

try:
    import pybsnn
except ImportError as exc:
    raise RuntimeError("pybsnn not found. Run repo-root `source init_env.sh` on board first.") from exc

IMG_SIZE = 518
PATCH_SIZE = 14
GRID_SIZE = IMG_SIZE // PATCH_SIZE  # 37
EMBED_DIM = 384
PATCH_DIM = 3 * PATCH_SIZE * PATCH_SIZE  # 588
NUM_TOKENS = GRID_SIZE * GRID_SIZE + 1  # 1370

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def detect_chip() -> str:
    compat_path = "/proc/device-tree/compatible"
    if os.path.exists(compat_path):
        with open(compat_path, "rb") as f:
            txt = f.read().decode("utf-8", errors="ignore").lower()
            if "a1000" in txt:
                return "a1000"
    return "c1200"


def load_meta(model_dir: str):
    metas = sorted(glob.glob(os.path.join(model_dir, "*.meta")))
    if not metas:
        raise FileNotFoundError(f"No .meta found in {model_dir}")
    with open(metas[0], "r", encoding="utf-8") as f:
        return json.load(f), metas[0]


def load_patch_embed_weights(path: str):
    raw = np.fromfile(path, dtype="<f4")
    n_w = EMBED_DIM * PATCH_DIM
    w = raw[:n_w].reshape(EMBED_DIM, PATCH_DIM)
    b = raw[n_w : n_w + EMBED_DIM]
    cls_tok = raw[n_w + EMBED_DIM : n_w + 2 * EMBED_DIM]
    pos = raw[n_w + 2 * EMBED_DIM :].reshape(NUM_TOKENS, EMBED_DIM)
    return w, b, cls_tok, pos


def get_tensor_info(meta: dict, section: str, tensor_name: str):
    sec = meta[section]
    for i in range(int(sec["num"])):
        t = sec[f"tensor_{i}"]
        if t.get("tensor_name") == tensor_name or t.get("name") == tensor_name:
            return t
    raise KeyError(f"Tensor '{tensor_name}' not found in {section}")


def quantize_whd_with_pitch(arr_ch_w: np.ndarray, t_info: dict) -> np.ndarray:
    """Quantize (C, W) float32 array into WHD raw uint8 bytes respecting pitch[0]."""
    scale = float(t_info["dequant_scale"][0])
    dtype_str = str(t_info["dtype"]).upper()
    w_pitch = int(t_info["Dim"]["pitch"][0])
    c_sz, w_sz = arr_ch_w.shape
    if dtype_str == "INT16":
        buf = np.zeros((c_sz, w_pitch), dtype=np.int16)
        buf[:, :w_sz] = np.clip(np.floor(arr_ch_w / scale + 0.5), -32768, 32767).astype(np.int16)
    else:
        buf = np.zeros((c_sz, w_pitch), dtype=np.int8)
        buf[:, :w_sz] = np.clip(np.floor(arr_ch_w / scale + 0.5), -128, 127).astype(np.int8)
    return np.ascontiguousarray(buf).reshape(-1).view(np.uint8)


def quantize_raw(arr: np.ndarray, t_info: dict) -> np.ndarray:
    scale = float(t_info["dequant_scale"][0])
    dtype_str = str(t_info["dtype"]).upper()
    if dtype_str == "INT16":
        q = np.clip(np.floor(arr / scale + 0.5), -32768, 32767).astype(np.int16)
    elif dtype_str == "UINT8":
        q = np.clip(np.floor(arr / scale + 0.5), 0, 255).astype(np.uint8)
    else:
        q = np.clip(np.floor(arr / scale + 0.5), -128, 127).astype(np.int8)
    return np.ascontiguousarray(q).reshape(-1).view(np.uint8)


def preprocess_and_patch_embed(img_bgr: np.ndarray, pe_weights) -> np.ndarray:
    w, b, cls_tok, pos = pe_weights
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    arr = img_resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN.reshape(1, 1, 3)) / IMAGENET_STD.reshape(1, 1, 3)
    nchw = arr.transpose(2, 0, 1)  # (3, 518, 518)
    patches = (
        nchw.reshape(3, GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE)
        .transpose(1, 3, 0, 2, 4)
        .reshape(GRID_SIZE * GRID_SIZE, PATCH_DIM)
    )
    tokens = patches @ w.T + b[None, :]  # (1369, 384)
    x = np.concatenate([cls_tok[None, :], tokens], axis=0) + pos  # (1370, 384)
    return np.ascontiguousarray(x.T, dtype=np.float32)  # (384, 1370)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sample_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    chip = detect_chip()

    parser = argparse.ArgumentParser(description="Depth-Anything-V2 ViT-S PyBSNN Demo")
    parser.add_argument("--chip", choices=["c1200", "a1000"], default=chip)
    parser.add_argument("--image", default=os.path.join(sample_root, "test_data", "demo01.jpg"))
    parser.add_argument("--output", default=os.path.join(script_dir, "pybsnn_result.jpg"))
    parser.add_argument("--pred-only", action="store_true")
    args = parser.parse_args()

    model_root = os.path.join(sample_root, "model", args.chip)
    part1_dir = os.path.join(model_root, f"depth-anything-v2-vits-part1-{args.chip}")
    part2_dir = os.path.join(model_root, f"depth-anything-v2-vits-part2-{args.chip}")
    pe_path = os.path.join(model_root, "depth_anything_v2_vits_patch_embed.bin")

    pe_weights = load_patch_embed_weights(pe_path)
    m1_meta, _ = load_meta(part1_dir)
    m2_meta, _ = load_meta(part2_dir)

    x0_info = get_tensor_info(m1_meta, "in_tensors", "x_0")
    p2_b2_info = get_tensor_info(m2_meta, "in_tensors", "feat_b2")
    p2_b5_info = get_tensor_info(m2_meta, "in_tensors", "x_b5")

    m1 = pybsnn.BSNNLite(part1_dir)
    m2 = pybsnn.BSNNLite(part2_dir)

    raw_bgr = cv2.imread(args.image)
    if raw_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {args.image}")

    t0 = time.monotonic()
    x0_cw = preprocess_and_patch_embed(raw_bgr, pe_weights)
    x0_bytes = quantize_whd_with_pitch(x0_cw, x0_info)
    t1 = time.monotonic()

    p1_outs = m1.inference([x0_bytes])
    t2 = time.monotonic()

    # Match outputs by index (0: feat_b2 DWH, 1: x_b5 WHD)
    feat_b2_bytes = quantize_raw(np.asarray(p1_outs[0], dtype=np.float32), p2_b2_info)
    x_b5_arr = np.asarray(p1_outs[1], dtype=np.float32)
    # PyBSNN returns dequantized HWC tensor (1, 1370, 384); transpose to (C=384, W=1370) for WHD packing
    x_b5_cw = np.ascontiguousarray(x_b5_arr.reshape(NUM_TOKENS, EMBED_DIM).T)
    x_b5_bytes = quantize_whd_with_pitch(x_b5_cw, p2_b5_info)
    t3 = time.monotonic()

    p2_outs = m2.inference([feat_b2_bytes, x_b5_bytes])
    t4 = time.monotonic()

    depth_raw = np.asarray(p2_outs[0], dtype=np.float32)
    depth_518 = depth_raw.reshape(IMG_SIZE, IMG_SIZE)
    depth_orig = cv2.resize(depth_518, (raw_bgr.shape[1], raw_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    dmin, dmax = float(depth_orig.min()), float(depth_orig.max())
    norm = ((depth_orig - dmin) / max(dmax - dmin, 1e-6) * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

    vis = colored if args.pred_only else np.hstack([raw_bgr, np.full((raw_bgr.shape[0], 20, 3), 255, dtype=np.uint8), colored])
    cv2.imwrite(args.output, vis)

    print(
        f"[{args.chip.upper()}] Pre+PE: {(t1-t0)*1000:.2f} ms | Part1: {(t2-t1)*1000:.2f} ms | "
        f"Bridge: {(t3-t2)*1000:.2f} ms | Part2: {(t4-t3)*1000:.2f} ms | "
        f"Depth range: [{dmin:.4f}, {dmax:.4f}] -> {args.output}"
    )

    m1.destroy()
    m2.destroy()


if __name__ == "__main__":
    main()
