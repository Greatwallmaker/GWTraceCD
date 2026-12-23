"""Stage-3 Supervised Few-Shot High-Recall Fine-Tuning & Evaluation on KH23 Curated Benchmark.

STRICT ZERO-LEAKAGE PROTOCOL:
  - Initializes directly from the GW3633-locked WallTopoCD checkpoint (`v3_full/best.pt`).
  - Fine-tunes ONLY on the 9 isolated calibration corridors (`KH-Train9`: 01, 08, 09, 10, 12,
    13, 17, 26, 32 — 52 real hand-annotated GT change instances + merged dual-epoch wall masks),
    which absorb 100% of corridors whose modern imagery overlapped GW3633 Train plus the
    adjacent 13_Qiansuo corridor.
  - Evaluates blindly on the 14 strictly disjoint unseen corridors (`KH-Eval14`: 03, 04, 05, 06,
    07, 11, 18, 21, 22, 23, 24, 25, 28, 29 — 46 GT change events, 7.27 km; 0/14 overlap with
    GW3633 Train; min bbox separation 1.81 km from KH-Train9).
  - Recall-oriented training & evaluation tailored to heritage destruction screening:
      * Higher positive weight (`pos_weight=10.0`) + dense positive sampling over all 52
        real annotated change instances + merged dual-epoch wall supervision (`wall_kh`, `wall_modern`)
        + 40% GW3633 cross-sensor simulated replay.
      * Evaluates Zero-Shot (`S1_ZeroShot`) vs Stage-3 Fine-Tuned (`S3_KH23_HighRecall`)
        in both Direct & Pan modes across thresholds tau in [0.15..0.50], reporting:
        Event Recall (Exact & <=10m), Length-Weighted Recall, Pixel Recall, Relaxed Recall
        (+-4px / +-8px), CL-Completeness, F2-score, Relaxed F2, Pixel F1, Flagged Area %,
        Workload Reduction %, plus per-driver & per-site breakdowns.
"""
import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import torch
from PIL import Image
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from walltopocd.utils.kh_infer import (
    build_valid_mask,
    cdf_match_gray,
    infer_single_site,
    prepare_pair,
    read_site_images,
)
from walltopocd.models import WallTopoCD, WallTopoCriterion
from walltopocd.utils.kh_cross_sensor import (
    CrossSensorGWDataset,
    ModelEMA,
    evaluate,
    resolve_dinov3_and_hfdeps,
    seed_everything,
)


def _load_mask_resized(path: Path, nw: int, nh: int) -> np.ndarray:
    arr = np.array(Image.open(path), dtype=np.uint8)
    if arr.shape != (nh, nw):
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return arr


def _rasterize_instance_polygons(site_dir: Path, tf_list, H1: int, W1: int, scale: float):
    """Return list of dicts with per-instance binary mask at inference scale (nh, nw).

    Natively reads coordinate-free local pixel-space `change_gt_polygons_px.json`
    (zero WGS84/CRS georeference). Falls back to legacy GeoJSON only if supplied externally.
    """
    nh = max(64, int(round(H1 * scale)))
    nw = max(64, int(round(W1 * scale)))
    px_path = site_dir / "change_gt_polygons_px.json"
    instances = []

    if px_path.is_file():
        px_obj = json.loads(px_path.read_text("utf-8"))
        for ft in px_obj.get("features", []):
            if ft.get("polarity") == "ignore":
                continue
            ring_px = ft.get("polygon_px") or []
            pts = [[int(round(float(col) * scale)), int(round(float(row) * scale))] for col, row in ring_px]
            m = np.zeros((nh, nw), dtype=np.uint8)
            if len(pts) >= 3:
                cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1)
            instances.append({
                "instance_uid": ft.get("instance_uid", ""),
                "driver_id": ft.get("driver_id", ""),
                "driver_cn": ft.get("driver_cn", ""),
                "driver_en": ft.get("driver_en", ""),
                "length_m": float(ft.get("length_m") or 0.0),
                "area_m2": float(ft.get("area_m2") or 0.0),
                "mask": m > 0,
            })
        return instances

    gj_path = site_dir / "change_gt_polygons.geojson"
    if not gj_path.is_file() or not tf_list:
        raise FileNotFoundError(f"Missing {px_path} (and no fallback GeoJSON + transform available).")
    gj = json.loads(gj_path.read_text("utf-8"))
    a, b, c, d, e, f = tf_list
    det = a * e - b * d
    for ft in gj.get("features", []):
        props = ft.get("properties", {})
        if props.get("polarity") == "ignore":
            continue
        g = ft.get("geometry") or {}
        if g.get("type") != "Polygon":
            continue
        ring = g["coordinates"][0]
        pts = []
        for lon, lat in ring:
            dx, dy = float(lon) - c, float(lat) - f
            col = (e * dx - b * dy) / det
            row = (-d * dx + a * dy) / det
            pts.append([int(round(col * scale)), int(round(row * scale))])
        m = np.zeros((nh, nw), dtype=np.uint8)
        if len(pts) >= 3:
            cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1)
        instances.append({
            "instance_uid": props.get("instance_uid", ""),
            "driver_id": props.get("driver_id", ""),
            "driver_cn": props.get("driver_cn", ""),
            "driver_en": props.get("driver_en", ""),
            "length_m": float(props.get("length_m") or 0.0),
            "area_m2": float(props.get("area_m2") or 0.0),
            "mask": m > 0,
        })
    return instances


def _resolve_site_dir(root: Path, site: str) -> Path:
    """Resolve corridor directory across both open-source (`root/sites/<site>`) and flat (`root/<site>`) layouts."""
    p_sites = root / "sites" / site
    if p_sites.is_dir():
        return p_sites
    return root / site


def _load_kh23_manifest(gt_root: Path):
    """Load KH23 corridor manifest & Train9/Eval14 splits from open-source CSV+TXT or legacy JSON."""
    csv_path = gt_root / "metadata" / "kh23_master_manifest.csv"
    t9_path = gt_root / "metadata" / "kh_train9.txt"
    e14_path = gt_root / "metadata" / "kh_eval14.txt"
    if csv_path.is_file():
        manifest_by_site = {}
        all23_sites = []
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rec = dict(r)
                rec["width"] = int(r["width"])
                rec["height"] = int(r["height"])
                rec["px_m"] = float(r["px_m"])
                rec["n_change"] = int(r["n_change"])
                manifest_by_site[r["site"]] = rec
                all23_sites.append(r["site"])
        if t9_path.is_file() and e14_path.is_file():
            train_sites = [x.strip() for x in t9_path.read_text("utf-8-sig").splitlines() if x.strip()]
            eval_sites = [x.strip() for x in e14_path.read_text("utf-8-sig").splitlines() if x.strip()]
        else:
            train_sites = [s for s in all23_sites if manifest_by_site[s].get("kh23_transfer_split") == "train9"]
            eval_sites = [s for s in all23_sites if manifest_by_site[s].get("kh23_transfer_split") == "eval14"]
        n_tr = sum(manifest_by_site[s]["n_change"] for s in train_sites)
        n_ev = sum(manifest_by_site[s]["n_change"] for s in eval_sites)
        return manifest_by_site, train_sites, eval_sites, all23_sites, n_tr, n_ev

    json_path = gt_root / "kh23_master_manifest.json"
    if not json_path.is_file():
        raise FileNotFoundError(
            f"Neither open-source '{csv_path}' nor legacy '{json_path}' found under --gt_root={gt_root}."
        )
    manifest = json.loads(json_path.read_text("utf-8"))
    manifest_by_site = {r["site"]: r for r in manifest["sites"]}
    train_sites = manifest["kh23_transfer_split_summary"]["train9_sites"]
    eval_sites = manifest["kh23_transfer_split_summary"]["eval14_sites"]
    all23_sites = [r["site"] for r in manifest["sites"]]
    n_tr = manifest["kh23_transfer_split_summary"]["train9_n_change"]
    n_ev = manifest["kh23_transfer_split_summary"]["eval14_n_change"]
    return manifest_by_site, train_sites, eval_sites, all23_sites, n_tr, n_ev


def build_dualview_maps(direct_dir: Path, pan_dir: Path, out_dual_dir: Path, sites: list):
    """Build pixel-wise Dual-View fusion maps by taking max(Direct, Pan) probabilities."""
    out_dual_dir.mkdir(parents=True, exist_ok=True)
    for site in sites:
        out_p = out_dual_dir / f"{site}.npz"
        if out_p.exists():
            continue
        d1 = np.load(direct_dir / f"{site}.npz")
        d2 = np.load(pan_dir / f"{site}.npz")
        np.savez_compressed(out_p, **{k: np.maximum(d1[k], d2[k]) for k in d1.files})


def extract_kh23_train_tiles(data_root: Path, gt_root: Path, train_sites: list, scale: float = 0.5, win: int = 512):
    """Extract clean real 512x512 training tiles from ONLY the 9 isolated KH-Train9 sites."""
    pos_tiles = []
    neg_wall_tiles = []
    neg_bg_tiles = []

    print(f"[KH23-Stage3] Extracting real GT tiles from {len(train_sites)} isolated Train9 sites:", flush=True)
    for site in train_sites:
        sdir = _resolve_site_dir(data_root, site)
        gdir = _resolve_site_dir(gt_root, site)
        kh, mod = read_site_images(sdir)
        h, w = kh.shape[:2]
        nh, nw = max(win, int(round(h * scale))), max(win, int(round(w * scale)))

        kh_s = cv2.resize(kh, (nw, nh), interpolation=cv2.INTER_AREA)
        mod_s = cv2.resize(mod, (nw, nh), interpolation=cv2.INTER_AREA)

        y_map = _load_mask_resized(gdir / "binary_change_0_1_255.png", nw, nh)
        la_map = _load_mask_resized(gdir / "wall_kh_mask_0_1_255.png", nw, nh)
        lb_map = _load_mask_resized(gdir / "wall_modern_mask_0_1_255.png", nw, nh)
        val_s = _load_mask_resized(gdir / "valid_overlap_mask.png", nw, nh) > 0

        # Ensure outer border nodata consistency
        y_map[~val_s] = 255
        # Soften 2px halo around GT change transition so boundary jitter isn't penalized as false positive
        chg_bool = (y_map == 1)
        if chg_bool.any():
            dil = cv2.dilate(chg_bool.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            halo = dil & (~chg_bool) & val_s
            y_map[halo] = 255

        mod_pan = (
            0.299 * mod_s[:, :, 0].astype(np.float32)
            + 0.587 * mod_s[:, :, 1].astype(np.float32)
            + 0.114 * mod_s[:, :, 2].astype(np.float32)
        ).round().clip(0, 255).astype(np.uint8)
        kh_pan = cdf_match_gray(kh_s, mod_pan, val_s)

        def crop_tile(cx, cy):
            x0 = int(np.clip(cx - win // 2, 0, max(0, nw - win)))
            y0 = int(np.clip(cy - win // 2, 0, max(0, nh - win)))
            if val_s[y0:y0 + win, x0:x0 + win].mean() < 0.25:
                return None
            return {
                "kh": kh_s[y0:y0 + win, x0:x0 + win].copy(),
                "kh_pan": kh_pan[y0:y0 + win, x0:x0 + win].copy(),
                "mod": mod_s[y0:y0 + win, x0:x0 + win].copy(),
                "mod_pan": mod_pan[y0:y0 + win, x0:x0 + win].copy(),
                "y": y_map[y0:y0 + win, x0:x0 + win].copy(),
                "la": la_map[y0:y0 + win, x0:x0 + win].copy(),
                "lb": lb_map[y0:y0 + win, x0:x0 + win].copy(),
            }

        # 1) Positive tiles centered on every annotated change component (multi-offset crops!)
        n_cc, cc_lab, cc_stats, cc_cent = cv2.connectedComponentsWithStats(chg_bool.astype(np.uint8), connectivity=8)
        offsets = [(0, 0), (-110, -70), (110, 70), (-70, 110), (70, -110)]
        n_pos_site = 0
        for cid in range(1, n_cc):
            area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if area < 10:
                continue
            cx, cy = int(round(cc_cent[cid][0])), int(round(cc_cent[cid][1]))
            # Also sample endpoints of long corridors (>400 px)
            ys_c, xs_c = np.where(cc_lab == cid)
            pts_sample = [(cx, cy)]
            if len(xs_c) > 300:
                pts_sample.append((int(xs_c[0]), int(ys_c[0])))
                pts_sample.append((int(xs_c[-1]), int(ys_c[-1])))
            for px_c, py_c in pts_sample:
                n_rep = 5 if area >= 120 else 3
                for ox, oy in offsets[:n_rep]:
                    t = crop_tile(px_c + ox, py_c + oy)
                    if t is not None and (t["y"] == 1).sum() >= 15:
                        pos_tiles.append(t)
                        n_pos_site += 1

        # 2) Intact dual-wall hard negatives & off-wall background negatives
        intact = (la_map == 1) & (lb_map == 1) & (y_map == 0) & val_s
        n_nw_site, n_bg_site = 0, 0
        for y0 in range(0, max(1, nh - win + 1), 256):
            for x0 in range(0, max(1, nw - win + 1), 256):
                if val_s[y0:y0 + win, x0:x0 + win].mean() < 0.45:
                    continue
                ysub = y_map[y0:y0 + win, x0:x0 + win]
                if (ysub == 1).any():
                    continue
                int_px = int(intact[y0:y0 + win, x0:x0 + win].sum())
                if int_px >= 250:
                    neg_wall_tiles.append({
                        "kh": kh_s[y0:y0 + win, x0:x0 + win].copy(),
                        "kh_pan": kh_pan[y0:y0 + win, x0:x0 + win].copy(),
                        "mod": mod_s[y0:y0 + win, x0:x0 + win].copy(),
                        "mod_pan": mod_pan[y0:y0 + win, x0:x0 + win].copy(),
                        "y": ysub.copy(),
                        "la": la_map[y0:y0 + win, x0:x0 + win].copy(),
                        "lb": lb_map[y0:y0 + win, x0:x0 + win].copy(),
                    })
                    n_nw_site += 1
                elif int_px == 0 and not (la_map[y0:y0 + win, x0:x0 + win] == 1).any() and not (lb_map[y0:y0 + win, x0:x0 + win] == 1).any():
                    if n_bg_site < 20:
                        neg_bg_tiles.append({
                            "kh": kh_s[y0:y0 + win, x0:x0 + win].copy(),
                            "kh_pan": kh_pan[y0:y0 + win, x0:x0 + win].copy(),
                            "mod": mod_s[y0:y0 + win, x0:x0 + win].copy(),
                            "mod_pan": mod_pan[y0:y0 + win, x0:x0 + win].copy(),
                            "y": ysub.copy(),
                            "la": la_map[y0:y0 + win, x0:x0 + win].copy(),
                            "lb": lb_map[y0:y0 + win, x0:x0 + win].copy(),
                        })
                        n_bg_site += 1

        print(f"  {site[:26]:26s} | gt_cc={n_cc-1:2d} ({int(chg_bool.sum()):5d}px) | pos={n_pos_site:3d}, intact_neg={n_nw_site:2d}, bg={n_bg_site:2d}", flush=True)

    print(f"[KH23-Stage3] TOTAL pool: pos={len(pos_tiles)}, intact_neg={len(neg_wall_tiles)}, bg={len(neg_bg_tiles)}", flush=True)
    return pos_tiles, neg_wall_tiles, neg_bg_tiles


class KH23HighRecallDataset(Dataset):
    """60% real KH-Train9 tiles (recall-heavy 55% pos / 30% intact-neg / 15% bg) + 40% GW3633 KH-sim replay."""
    def __init__(self, pos_tiles, neg_wall_tiles, neg_bg_tiles, gw_replay_ds, epoch_samples: int = 1200, seed: int = 42):
        self.pos_tiles = pos_tiles
        self.neg_wall_tiles = neg_wall_tiles
        self.neg_bg_tiles = neg_bg_tiles
        self.gw_ds = gw_replay_ds
        self.epoch_samples = epoch_samples
        self.seed = seed
        self.epoch = 0
        self.plan = []
        self.set_epoch(0)

    def set_epoch(self, ep: int):
        self.epoch = ep
        self.gw_ds.set_epoch(ep + 200)
        rng = np.random.default_rng(self.seed + ep * 3571)
        n_kh = int(round(self.epoch_samples * 0.60))
        n_gw = self.epoch_samples - n_kh
        n_kh_pos = int(round(n_kh * 0.55))
        n_kh_nw = int(round(n_kh * 0.30))
        n_kh_bg = n_kh - n_kh_pos - n_kh_nw

        plan = []
        for _ in range(n_kh_pos):
            plan.append(("kh_pos", int(rng.integers(len(self.pos_tiles)))))
        for _ in range(n_kh_nw):
            plan.append(("kh_nw", int(rng.integers(len(self.neg_wall_tiles)))))
        for _ in range(n_kh_bg):
            if self.neg_bg_tiles:
                plan.append(("kh_bg", int(rng.integers(len(self.neg_bg_tiles)))))
            else:
                plan.append(("kh_nw", int(rng.integers(len(self.neg_wall_tiles)))))
        for k in range(n_gw):
            plan.append(("gw", k % len(self.gw_ds)))
        rng.shuffle(plan)
        self.plan = plan

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, idx):
        kind, sub_i = self.plan[idx]
        if kind == "gw":
            return self.gw_ds[sub_i]

        pool = self.pos_tiles if kind == "kh_pos" else (self.neg_wall_tiles if kind == "kh_nw" else self.neg_bg_tiles)
        t = pool[sub_i]
        rng = np.random.default_rng(self.seed + self.epoch * 99991 + idx * 17)

        if rng.random() < 0.70:
            a = np.repeat(t["kh"][:, :, None], 3, axis=2)
            b = t["mod"].copy()
        else:
            a = np.repeat(t["kh_pan"][:, :, None], 3, axis=2)
            b = np.repeat(t["mod_pan"][:, :, None], 3, axis=2)

        y = t["y"].copy()
        la = t["la"].copy()
        lb = t["lb"].copy()

        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        if k:
            a, b, y, la, lb = np.rot90(a, k), np.rot90(b, k), np.rot90(y, k), np.rot90(la, k), np.rot90(lb, k)
        if flip:
            a, b, y, la, lb = a[:, ::-1], b[:, ::-1], y[:, ::-1], la[:, ::-1], lb[:, ::-1]

        if rng.random() < 0.45:
            s = int(rng.integers(400, 504))
            y0 = int(rng.integers(0, 512 - s + 1))
            x0 = int(rng.integers(0, 512 - s + 1))
            a = cv2.resize(a[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
            b = cv2.resize(b[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
            y = cv2.resize(y[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            la = cv2.resize(la[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            lb = cv2.resize(lb[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)

        if rng.random() < 0.65:
            c1 = float(rng.uniform(0.80, 1.22))
            b1 = float(rng.uniform(-16.0, 16.0))
            af = a.astype(np.float32)
            a = np.clip((af - af.mean()) * c1 + af.mean() + b1, 0, 255).astype(np.uint8)
        if rng.random() < 0.50:
            c2 = float(rng.uniform(0.86, 1.15))
            b2 = float(rng.uniform(-12.0, 12.0))
            bf = b.astype(np.float32)
            b = np.clip((bf - bf.mean()) * c2 + bf.mean() + b2, 0, 255).astype(np.uint8)

        # Shift jitter on negative tiles + gentle shift on positives for cross-site GCP tolerance
        if kind != "kh_pos" and rng.random() < 0.55:
            dx = float(rng.uniform(-5.0, 5.0))
            dy = float(rng.uniform(-5.0, 5.0))
            M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            b = cv2.warpAffine(b, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            lb = cv2.warpAffine(lb, M, (512, 512), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

        return {
            "a": torch.from_numpy(a.transpose(2, 0, 1).copy()).float().div_(255.0),
            "b": torch.from_numpy(b.transpose(2, 0, 1).copy()).float().div_(255.0),
            "label": torch.from_numpy((y == 1).astype(np.float32))[None],
            "valid": torch.from_numpy((y != 255).astype(np.float32))[None],
            "label_A": torch.from_numpy((la == 1).astype(np.float32))[None],
            "valid_A": torch.from_numpy((la != 255).astype(np.float32))[None],
            "label_B": torch.from_numpy((lb == 1).astype(np.float32))[None],
            "valid_B": torch.from_numpy((lb != 255).astype(np.float32))[None],
            "idx": -1,
        }


def run_inference_all23(model, data_root: Path, sites: list, mode: str, out_maps_dir: Path, scale: float = 0.5, batch_size: int = 4, tta: bool = True):
    out_maps_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for i, site in enumerate(sites, 1):
        npz_path = out_maps_dir / f"{site}.npz"
        if npz_path.exists():
            continue
        t0 = time.time()
        kh, mod = read_site_images(_resolve_site_dir(data_root, site))
        valid_1x = build_valid_mask(kh, mod, erode_px=16)
        img_a, img_b, val_s = prepare_pair(kh, mod, valid_1x, mode=mode, scale=scale)
        res = infer_single_site(model, img_a, img_b, val_s, win=512, stride=256, batch_size=batch_size, tta=tta)
        np.savez_compressed(
            npz_path,
            prob_chg=(res["prob_chg"] * 255.0).round().clip(0, 255).astype(np.uint8),
            prob_dis=(res["prob_dis"] * 255.0).round().clip(0, 255).astype(np.uint8),
            prob_app=(res["prob_app"] * 255.0).round().clip(0, 255).astype(np.uint8),
            prob_wa=(res["prob_wa"] * 255.0).round().clip(0, 255).astype(np.uint8),
            prob_wb=(res["prob_wb"] * 255.0).round().clip(0, 255).astype(np.uint8),
        )
        print(f"  [Infer {mode} {i:2d}/{len(sites)}] {site[:26]:26s} | wins={res['n_windows']:3d} | {time.time()-t0:.1f}s", flush=True)


def evaluate_kh23_maps(maps_dir: Path, gt_root: Path, eval_sites: list, manifest_by_site: dict, thresholds=(0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50), scale: float = 0.5):
    """Comprehensive high-recall & operational screening evaluation on KH-Eval14."""
    # Preload per-site arrays & instance masks once
    cache = {}
    for site in eval_sites:
        sm = manifest_by_site[site]
        gdir = _resolve_site_dir(gt_root, site)
        meta = json.loads((gdir / "meta.json").read_text("utf-8"))
        d = np.load(maps_dir / f"{site}.npz")
        prob = d["prob_chg"].astype(np.float32) / 255.0
        nh, nw = prob.shape
        gt_bin = _load_mask_resized(gdir / "binary_change_0_1_255.png", nw, nh)
        valid = (_load_mask_resized(gdir / "valid_overlap_mask.png", nw, nh) > 0) & (gt_bin != 255)
        gt_pos = (gt_bin == 1) & valid
        wkh = _load_mask_resized(gdir / "wall_kh_mask_0_1_255.png", nw, nh) == 1
        wmd = _load_mask_resized(gdir / "wall_modern_mask_0_1_255.png", nw, nh) == 1
        # 30 m corridor around either epoch wall (at 0.5x, px_m ~ 0.525 -> 30m ~ 57px)
        px_m = float(sm["px_m"]) / scale
        gt_skel = skeletonize(gt_pos) if gt_pos.any() else np.zeros((nh, nw), dtype=bool)
        instances = _rasterize_instance_polygons(gdir, meta.get("transform"), sm["height"], sm["width"], scale)
        # Precompute 10m dilated mask for each instance (~19 px at 0.5x)
        r10 = max(3, int(round(10.0 / px_m)))
        k10 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r10 + 1, 2 * r10 + 1))
        for inst in instances:
            inst["mask_val"] = inst["mask"] & valid
            inst["mask_10m"] = (cv2.dilate(inst["mask_val"].astype(np.uint8), k10) > 0) & valid
        cache[site] = {
            "prob": prob,
            "prob_wa": d["prob_wa"].astype(np.float32) / 255.0,
            "prob_wb": d["prob_wb"].astype(np.float32) / 255.0,
            "valid": valid,
            "gt_pos": gt_pos,
            "gt_skel": gt_skel,
            "wkh": wkh,
            "wmd": wmd,
            "px_m": px_m,
            "instances": instances,
        }

    k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))   # +-4px (~2.1m)
    k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))  # +-8px (~4.2m)

    sweep_rows = []
    detail_by_thr = {}

    for thr in thresholds:
        tp = fp = fn = 0
        rtp4_p = rtp4_g = pred_tot = gt_tot = 0
        rtp8_g = 0
        cl_hit = cl_tot = 0
        valid_tot = 0
        wa_sum = wa_cnt = wb_sum = wb_cnt = 0.0

        inst_tot = inst_hit_ex = inst_hit_10m = 0
        len_tot = len_hit_ex = len_hit_10m = 0.0
        drv_stats = defaultdict(lambda: {"n": 0, "hit_ex": 0, "hit_10m": 0, "len_tot": 0.0, "len_ex": 0.0, "len_10m": 0.0, "cn": ""})
        site_rows = []

        for site in eval_sites:
            c = cache[site]
            pred = (c["prob"] >= thr) & c["valid"]
            gt = c["gt_pos"]
            val = c["valid"]

            s_tp = int((pred & gt).sum())
            s_fp = int((pred & (~gt)).sum())
            s_fn = int(((~pred) & gt).sum())
            s_pred = int(pred.sum())
            s_gt = int(gt.sum())
            s_val = int(val.sum())

            tp += s_tp; fp += s_fp; fn += s_fn
            pred_tot += s_pred; gt_tot += s_gt; valid_tot += s_val

            pred_d4 = cv2.dilate(pred.astype(np.uint8), k4) > 0
            gt_d4 = cv2.dilate(gt.astype(np.uint8), k4) > 0
            pred_d8 = cv2.dilate(pred.astype(np.uint8), k8) > 0

            s_r4g = int((gt & pred_d4).sum())
            s_r4p = int((pred & gt_d4).sum())
            s_r8g = int((gt & pred_d8).sum())
            rtp4_g += s_r4g; rtp4_p += s_r4p; rtp8_g += s_r8g

            s_cl_tot = int(c["gt_skel"].sum())
            s_cl_hit = int((c["gt_skel"] & pred_d4).sum())
            cl_tot += s_cl_tot; cl_hit += s_cl_hit

            if c["wkh"].any():
                wa_sum += float(c["prob_wa"][c["wkh"] & val].sum())
                wa_cnt += float((c["wkh"] & val).sum())
            if c["wmd"].any():
                wb_sum += float(c["prob_wb"][c["wmd"] & val].sum())
                wb_cnt += float((c["wmd"] & val).sum())

            s_n = len(c["instances"])
            s_hex = s_h10 = 0
            s_ltot = s_lex = s_l10 = 0.0
            for inst in c["instances"]:
                ov_ex = int((pred & inst["mask_val"]).sum())
                ov_10 = int((pred & inst["mask_10m"]).sum())
                area_i = max(1, int(inst["mask_val"].sum()))
                hit_ex = (ov_ex >= 8) or (ov_ex / area_i >= 0.08)
                hit_10 = (ov_10 >= 12) or hit_ex
                lm = inst["length_m"]
                inst_tot += 1; s_n_i = 1
                len_tot += lm; s_ltot += lm
                if hit_ex:
                    inst_hit_ex += 1; s_hex += 1; len_hit_ex += lm; s_lex += lm
                if hit_10:
                    inst_hit_10m += 1; s_h10 += 1; len_hit_10m += lm; s_l10 += lm
                ds = drv_stats[inst["driver_id"]]
                ds["cn"] = inst["driver_cn"]
                ds["n"] += 1; ds["len_tot"] += lm
                if hit_ex:
                    ds["hit_ex"] += 1; ds["len_ex"] += lm
                if hit_10:
                    ds["hit_10m"] += 1; ds["len_10m"] += lm

            site_rows.append({
                "site": site,
                "n_events": s_n,
                "hit_exact": s_hex,
                "hit_10m": s_h10,
                "event_rec_10m": round(s_h10 / max(1, s_n), 4),
                "len_tot_m": round(s_ltot, 1),
                "len_rec_10m": round(s_l10 / max(1e-6, s_ltot), 4),
                "px_rec": round(s_tp / max(1, s_gt), 4),
                "relax4_rec": round(s_r4g / max(1, s_gt), 4),
                "cl_comp": round(s_cl_hit / max(1, s_cl_tot), 4),
                "flagged_area_pct": round(100.0 * s_pred / max(1, s_val), 3),
            })

        eps = 1e-10
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        f1 = 2 * prec * rec / (prec + rec + eps)
        f2 = 5 * prec * rec / (4 * prec + rec + eps)
        r4_p = rtp4_p / (pred_tot + eps)
        r4_r = rtp4_g / (gt_tot + eps)
        r4_f1 = 2 * r4_p * r4_r / (r4_p + r4_r + eps)
        r4_f2 = 5 * r4_p * r4_r / (4 * r4_p + r4_r + eps)
        r8_r = rtp8_g / (gt_tot + eps)
        cl_c = cl_hit / max(1, cl_tot)
        flag_pct = 100.0 * pred_tot / max(1, valid_tot)

        len_rec_ex_raw = len_hit_ex / max(1e-6, len_tot)
        len_rec_10m_raw = len_hit_10m / max(1e-6, len_tot)
        row = {
            "thr": thr,
            "event_tot": inst_tot,
            "event_hit_exact": inst_hit_ex,
            "event_rec_exact": round(inst_hit_ex / max(1, inst_tot), 4),
            "event_hit_10m": inst_hit_10m,
            "event_rec_10m": round(inst_hit_10m / max(1, inst_tot), 4),
            "len_rec_exact": round(len_rec_ex_raw, 6),
            "len_rec_10m": round(len_rec_10m_raw, 6),
            "px_recall": round(rec, 4),
            "px_precision": round(prec, 4),
            "px_f1": round(f1, 4),
            "px_f2": round(f2, 4),
            "relax4_rec": round(r4_r, 4),
            "relax4_prec": round(r4_p, 4),
            "relax4_f1": round(r4_f1, 4),
            "relax4_f2": round(r4_f2, 4),
            "relax8_rec": round(r8_r, 4),
            "cl_comp": round(cl_c, 4),
            "flagged_area_pct": round(flag_pct, 3),
            "workload_reduction_pct": round(100.0 - flag_pct, 3),
            "mean_wa_kh": round(wa_sum / max(1.0, wa_cnt), 4),
            "mean_wb_mod": round(wb_sum / max(1.0, wb_cnt), 4),
        }
        sweep_rows.append(row)
        drv_list = []
        for did, ds in sorted(drv_stats.items(), key=lambda kv: -kv[1]["n"]):
            drv_list.append({
                "driver_id": did,
                "driver_cn": ds["cn"],
                "n_events": ds["n"],
                "hit_exact": ds["hit_ex"],
                "rec_exact": round(ds["hit_ex"] / max(1, ds["n"]), 4),
                "hit_10m": ds["hit_10m"],
                "rec_10m": round(ds["hit_10m"] / max(1, ds["n"]), 4),
                "len_tot_m": round(ds["len_tot"], 1),
                "len_rec_exact": round(ds["len_ex"] / max(1e-6, ds["len_tot"]), 6),
                "len_rec_10m": round(ds["len_10m"] / max(1e-6, ds["len_tot"]), 6),
            })
        detail_by_thr[str(thr)] = {"drivers": drv_list, "sites": site_rows}

    return sweep_rows, detail_by_thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="./data/GW3633_KH23_v1.0/KH23", help="KH23 root directory containing sites/ (or flat corridor folders).")
    ap.add_argument("--gt_root", default="", help="Optional separate KH23 ground-truth root (defaults to --data_root).")
    ap.add_argument("--cache_dir", default="./caches/gw3633", help="GW3633 memmap cache directory for cross-sensor replay.")
    ap.add_argument("--init_ckpt", required=True, help="Path to GW3633 pretrained checkpoint (best.pt).")
    ap.add_argument("--backbone_dir", default=None, help="Optional path to DINOv3 ViT-L/16 (SAT-493M) weights (overrides WALLTOPOCD_DINOV3_SAT_DIR).")
    ap.add_argument("--out_dir", default="./outputs/kh23_stage3", help="Output directory for checkpoints, probability maps, and metrics.")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--eff_batch", type=int, default=16)
    ap.add_argument("--val_batch_size", type=int, default=8, help="Batch size for simulated cross-sensor validation.")
    ap.add_argument("--infer_batch_size", type=int, default=6, help="Batch size for sliding-window KH23 corridor inference.")
    ap.add_argument("--val_every_epoch", action="store_true", help="Run val_kh_sim after every epoch (default: final epoch only, matching paper runs).")
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=1e-4)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--epoch_samples", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--no_tta", action="store_true", help="Disable horizontal-flip TTA during sliding-window inference.")
    ap.add_argument("--eval_only_sites", action="store_true", help="Run inference only on the 14 KH-Eval14 corridors instead of all 23.")
    args = ap.parse_args()

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    data_root = Path(args.data_root)
    gt_root = Path(args.gt_root) if args.gt_root else data_root
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_tta = not args.no_tta

    manifest_by_site, train_sites, eval_sites, all23_sites, n_tr, n_ev = _load_kh23_manifest(gt_root)
    infer_sites = eval_sites if args.eval_only_sites else all23_sites

    print(f"[KH23] Train9={len(train_sites)} corridors ({n_tr} events) | "
          f"Eval14={len(eval_sites)} held-out evaluation corridors ({n_ev} events)", flush=True)

    dino_dir, hf_dir = resolve_dinov3_and_hfdeps(args.backbone_dir)
    model = WallTopoCD(
        dinov3_dir=dino_dir, hfdeps_dir=hf_dir,
        use_ab_labels=True, unfreeze_last_n=6, dino_img_size=512, bsc_radius=2,
    ).cuda()
    ck0 = torch.load(args.init_ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(ck0["model"])
    print(f"[KH23] Loaded GW3633 WallTopoCD init from {args.init_ckpt}", flush=True)

    # 1. Run Zero-Shot (S1) inference under identical protocol + Dual-View max fusion
    s1_dir_direct = out_dir / "preds_S1_zeroshot_direct_05x"
    s1_dir_pan = out_dir / "preds_S1_zeroshot_pan_05x"
    s1_dir_dual = out_dir / "preds_S1_zeroshot_dualfusion_05x"
    run_inference_all23(model, data_root, infer_sites, mode="direct", out_maps_dir=s1_dir_direct, scale=0.5, batch_size=args.infer_batch_size, tta=use_tta)
    run_inference_all23(model, data_root, infer_sites, mode="pan_harmonized", out_maps_dir=s1_dir_pan, scale=0.5, batch_size=args.infer_batch_size, tta=use_tta)
    build_dualview_maps(s1_dir_direct, s1_dir_pan, s1_dir_dual, infer_sites)
    torch.cuda.empty_cache()

    # 2. Stage-3 Supervised High-Recall Fine-Tuning on KH-Train9 (directly from GW3633 WallTopoCD)
    best_pt = out_dir / "best.pt"
    history = []
    if not (args.skip_train and best_pt.exists()):
        pos_tiles, neg_wall_tiles, neg_bg_tiles = extract_kh23_train_tiles(data_root, gt_root, train_sites, scale=0.5, win=512)
        gw_replay = CrossSensorGWDataset(
            args.cache_dir, "train", augment=True, balanced_pos_ratio=0.55,
            epoch_samples=args.epoch_samples, kh_prob=0.85, dual_pan_prob=0.30, shift_px=5.5, seed=args.seed + 13,
        )
        train_ds = KH23HighRecallDataset(pos_tiles, neg_wall_tiles, neg_bg_tiles, gw_replay, epoch_samples=args.epoch_samples, seed=args.seed)
        val_kh = CrossSensorGWDataset(args.cache_dir, "val", augment=False, eval_kh_sim=True, seed=args.seed)

        bb_params, head_params = [], []
        for k, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (bb_params if k.startswith("backbone.") else head_params).append(p)
        opt = torch.optim.AdamW([
            {"params": bb_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ], weight_decay=1e-4)

        def lr_lambda(ep):
            prog = ep / max(1, args.epochs)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        ema = ModelEMA(model, decay=0.990)
        criterion = WallTopoCriterion(
            use_ab_labels=True, use_cldice=True, pos_weight=args.pos_weight,
            wall_hard_weight=2.0, border_weight=1.5, cldice_weight=0.08, cldice_iters=3, use_ori_loss=True,
        ).cuda()

        accum = max(1, args.eff_batch // args.micro_batch)
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            train_ds.set_epoch(ep)
            loader = DataLoader(train_ds, batch_size=args.micro_batch, shuffle=True, num_workers=3, pin_memory=True, drop_last=True)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_st = 0
            for step, batch in enumerate(loader, 1):
                a = batch["a"].cuda(non_blocking=True)
                b = batch["b"].cuda(non_blocking=True)
                gpu_b = {k: v.cuda(non_blocking=True) for k, v in batch.items() if k not in ("a", "b", "idx")}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(a, b)
                loss, _ = criterion(out, gpu_b, epoch=ep + 10)
                (loss / accum).backward()
                loss_sum += float(loss.detach())
                n_st += 1
                if step % accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(bb_params + head_params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    ema.update(model)
            sched.step()

            ema.apply_shadow(model)
            torch.cuda.empty_cache()
            if args.val_every_epoch or ep == args.epochs:
                m_val = evaluate(model, val_kh, batch_size=args.val_batch_size)
            else:
                m_val = {"F1": 0.0, "R": 0.0, "FAR": 0.0}
            if ep == args.epochs:
                torch.save({
                    "model": model.state_dict(),
                    "epoch": ep,
                    "train_sites": train_sites,
                    "eval_sites": eval_sites,
                    "pos_weight": args.pos_weight,
                    "val_kh_sim": m_val,
                }, best_pt)
            ema.restore(model)
            torch.cuda.empty_cache()

            dt = time.time() - t0
            history.append({"epoch": ep, "loss": round(loss_sum / max(1, n_st), 4), "val_kh_sim_ema": m_val, "sec": round(dt, 1)})
            print(f"[KH23-S3 Ep {ep:02d}/{args.epochs}] ({dt:.1f}s) loss={loss_sum/max(1,n_st):.4f} | "
                  f"val_kh_sim(EMA) F1={m_val['F1']:.4f} R={m_val['R']:.4f} FAR={m_val['FAR']:.4f}", flush=True)

    # 3. Load fine-tuned EMA weights and run inference (Direct, Pan, Dual-View)
    torch.cuda.empty_cache()
    ck_s3 = torch.load(best_pt, map_location="cuda", weights_only=False)
    model.load_state_dict(ck_s3["model"])
    s3_dir_direct = out_dir / "preds_S3_kh23_direct_05x"
    s3_dir_pan = out_dir / "preds_S3_kh23_pan_05x"
    s3_dir_dual = out_dir / "preds_S3_kh23_dualfusion_05x"
    run_inference_all23(model, data_root, infer_sites, mode="direct", out_maps_dir=s3_dir_direct, scale=0.5, batch_size=args.infer_batch_size, tta=use_tta)
    run_inference_all23(model, data_root, infer_sites, mode="pan_harmonized", out_maps_dir=s3_dir_pan, scale=0.5, batch_size=args.infer_batch_size, tta=use_tta)
    build_dualview_maps(s3_dir_direct, s3_dir_pan, s3_dir_dual, infer_sites)

    # 4. Quantitative evaluation on strictly unseen KH-Eval14
    summary_all = {"train_sites": train_sites, "eval_sites": eval_sites, "history": history, "methods": {}}
    print("\n=== QUANTITATIVE EVALUATION ON STRICTLY UNSEEN KH-Eval14 (14 sites, 46 events, 7.27 km) ===", flush=True)
    for tag, mdir in [
        ("S1_ZeroShot_Direct", s1_dir_direct),
        ("S1_ZeroShot_Pan", s1_dir_pan),
        ("S1_ZeroShot_DualFusion", s1_dir_dual),
        ("S3_KH23_Direct", s3_dir_direct),
        ("S3_KH23_Pan", s3_dir_pan),
        ("S3_KH23_DualFusion", s3_dir_dual),
    ]:
        sw, det = evaluate_kh23_maps(mdir, gt_root, eval_sites, manifest_by_site)
        summary_all["methods"][tag] = {"sweep": sw, "detail_by_thr": det}
        print(f"\n--- {tag} (KH-Eval14) ---", flush=True)
        print(f"{'Thr':>5} {'EvExact':>10} {'Ev10m':>10} {'Len10m':>7} {'PxRec':>7} {'R4Rec':>7} {'CLComp':>7} {'R4_F2':>7} {'PxF1':>7} {'Flag%':>7} {'W_kh':>6} {'W_md':>6}")
        for r in sw:
            print(f"{r['thr']:5.2f} {r['event_hit_exact']:2d}/{r['event_tot']:2d}({100*r['event_rec_exact']:4.1f}%) "
                  f"{r['event_hit_10m']:2d}/{r['event_tot']:2d}({100*r['event_rec_10m']:4.1f}%) "
                  f"{100*r['len_rec_10m']:6.1f}% {r['px_recall']:7.4f} {r['relax4_rec']:7.4f} {r['cl_comp']:7.4f} "
                  f"{r['relax4_f2']:7.4f} {r['px_f1']:7.4f} {r['flagged_area_pct']:6.2f}% {r['mean_wa_kh']:6.3f} {r['mean_wb_mod']:6.3f}", flush=True)

    # Save complete JSON & flat CSV
    (out_dir / "kh23_eval14_results.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")
    flat_rows = []
    for tag, mobj in summary_all["methods"].items():
        for r in mobj["sweep"]:
            flat_rows.append({"method": tag, **r})
    with open(out_dir / "kh23_eval14_sweep.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)
    print(f"\n[KH23-Stage3] ALL DONE! Saved {out_dir / 'kh23_eval14_results.json'}", flush=True)


if __name__ == "__main__":
    main()
