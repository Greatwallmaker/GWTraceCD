"""Build unified uint8 memmap caches for GW3633 and WRCD benchmarks.

Unified on-disk cache encoding across BOTH datasets:
  - A.npy, B.npy:                        (N, 512, 512, 3) uint8 RGB
  - label.npy, label_A.npy, label_B.npy: (N, 512, 512) uint8 in {0=bg, 1=fg, 255=ignore}
  - manifest.json:                       [{"idx": i, "filename": name, "split": "train"|"val"}, ...]

Usage:
  python tools/build_caches.py --dataset gw3633 --data_dir ./data/GW3633_KH23_v1.0/GW3633 --cache_dir ./caches/gw3633
  python tools/build_caches.py --dataset wrcd   --data_dir ./data/WRCD/data              --cache_dir ./caches/wrcd
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def load_list(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip()]


def encode_label(img_u8: np.ndarray, gt_mode: str) -> np.ndarray:
    out = np.zeros_like(img_u8, dtype=np.uint8)
    if gt_mode == "gw3633":
        out[(img_u8 == 127) | (img_u8 == 128)] = 1
        out[img_u8 == 255] = 255
    else:  # binary255 (WRCD)
        out[img_u8 > 127] = 1
    return out


def build_full_cache(data_dir: Path, cache_dir: Path, gt_mode: str, tag: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_names = load_list(data_dir / "list" / "train.txt")
    eval_list = data_dir / "list" / "test.txt"
    if not eval_list.exists():
        eval_list = data_dir / "list" / "val.txt"
    eval_names = load_list(eval_list)

    rows = []
    for name in train_names:
        rows.append({"idx": len(rows), "filename": name, "split": "train"})
    for name in eval_names:
        rows.append({"idx": len(rows), "filename": name, "split": "val"})
    n = len(rows)
    t0 = time.time()

    for sub in ("A", "B"):
        out_p = cache_dir / f"{sub}.npy"
        if out_p.exists():
            print(f"[{tag}] {out_p} exists, skipping.")
            continue
        arr = np.lib.format.open_memmap(out_p, mode="w+", dtype=np.uint8, shape=(n, 512, 512, 3))

        def _read_rgb(r):
            return r["idx"], np.array(Image.open(data_dir / sub / r["filename"]).convert("RGB"), dtype=np.uint8)

        with ThreadPoolExecutor(max_workers=16) as ex:
            for idx, img in ex.map(_read_rgb, rows):
                arr[idx] = img
        arr.flush()
        print(f"[{tag}] Built {out_p} ({n}x512x512x3) in {time.time() - t0:.1f}s")

    for sub in ("label", "label_A", "label_B"):
        if not (data_dir / sub).exists():
            print(f"[{tag}] {data_dir / sub} not found, skipping {sub}.npy.")
            continue
        out_p = cache_dir / f"{sub}.npy"
        if out_p.exists():
            print(f"[{tag}] {out_p} exists, skipping.")
            continue
        arr = np.lib.format.open_memmap(out_p, mode="w+", dtype=np.uint8, shape=(n, 512, 512))

        def _read_lbl(r):
            raw = np.array(Image.open(data_dir / sub / r["filename"]).convert("L"), dtype=np.uint8)
            return r["idx"], encode_label(raw, gt_mode)

        with ThreadPoolExecutor(max_workers=16) as ex:
            for idx, enc in ex.map(_read_lbl, rows):
                arr[idx] = enc
        arr.flush()
        print(f"[{tag}] Built {out_p} ({n}x512x512, gt_mode={gt_mode}) in {time.time() - t0:.1f}s")

    with open(cache_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"[{tag}] Saved manifest.json (train={len(train_names)}, val/test={len(eval_names)})")


def build_gw3633_ab(data_dir: Path, cache_dir: Path) -> None:
    manifest_p = cache_dir / "manifest.json"
    if not manifest_p.exists():
        build_full_cache(data_dir, cache_dir, gt_mode="gw3633", tag="gw3633")
        return
    rows = sorted(json.loads(manifest_p.read_text(encoding="utf-8")), key=lambda r: r["idx"])
    n = len(rows)
    t0 = time.time()
    for sub in ("label_A", "label_B"):
        out_p = cache_dir / f"{sub}.npy"
        if out_p.exists():
            print(f"[gw3633] {out_p} already exists, skipping.")
            continue
        arr = np.lib.format.open_memmap(out_p, mode="w+", dtype=np.uint8, shape=(n, 512, 512))

        def _read(r):
            raw = np.array(Image.open(data_dir / sub / r["filename"]).convert("L"), dtype=np.uint8)
            return r["idx"], encode_label(raw, "gw3633")

        with ThreadPoolExecutor(max_workers=16) as ex:
            for idx, enc in ex.map(_read, rows):
                arr[idx] = enc
        arr.flush()
        print(f"[gw3633] Built {out_p} ({n}x512x512, {{0,1,255}}) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build uint8 memmap caches for GW3633 or WRCD.")
    ap.add_argument("--dataset", choices=("gw3633", "gw3633_ab", "wrcd"), required=True)
    ap.add_argument("--work_dir", default=None, help="Optional workspace root containing data/ and cache/ subfolders.")
    ap.add_argument("--data_dir", default=None, help="Explicit dataset directory containing A/, B/, label/, list/.")
    ap.add_argument("--cache_dir", default=None, help="Explicit output directory for *.npy caches and manifest.json.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else (Path(args.work_dir) / "data" if args.work_dir else None)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (Path(args.work_dir) / "cache" if args.work_dir else None)
    if data_dir is None or cache_dir is None:
        ap.error("Provide either --work_dir or both --data_dir and --cache_dir.")

    if args.dataset == "gw3633":
        build_full_cache(data_dir, cache_dir, gt_mode="gw3633", tag="gw3633")
    elif args.dataset == "gw3633_ab":
        build_gw3633_ab(data_dir, cache_dir)
    else:
        build_full_cache(data_dir, cache_dir, gt_mode="binary255", tag="wrcd")


if __name__ == "__main__":
    main()
