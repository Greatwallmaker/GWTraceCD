"""Unified Sliding-Window Inference & Change Candidate Extractor for the 32 KeyHole<->Modern Sites.

Supports Stage 1 (Zero-Shot v3_full), Stage 2 (Sensor-Simulation Cross-Sensor),
and Stage 3 (Site-Isolated Few-Shot) under identical protocols.

Modes:
  - direct:         T1 = [KH, KH, KH] (raw grayscale), T2 = Modern RGB
  - pan_harmonized: T1 = CDF-matched [KH, KH, KH], T2 = [Mod_Pan, Mod_Pan, Mod_Pan]
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import tifffile
import torch

from walltopocd.models import WallTopoCD


def resolve_dinov3_and_hfdeps(backbone_dir: str = None):
    dino_dir = backbone_dir or os.environ.get("WALLTOPOCD_DINOV3_SAT_DIR") or os.environ.get("WALLTOPOCD_DINOV3_DIR")
    hf_dir = os.environ.get("WALLTOPOCD_HFDEPS_DIR") or None
    if not dino_dir or not Path(dino_dir).exists():
        raise FileNotFoundError("Set WALLTOPOCD_DINOV3_SAT_DIR or pass --backbone_dir to DINOv3 ViT-L/16 (SAT-493M).")
    return dino_dir, hf_dir


def load_ckpt(path: Path, map_location="cuda"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def read_site_images(site_dir: Path):
    kh = tifffile.imread(str(site_dir / "kh_registered_manual.tif"))
    if kh.ndim == 3:
        kh = kh[0] if kh.shape[0] <= 4 else kh[:, :, 0]
    kh = kh.astype(np.uint8)

    mod = tifffile.imread(str(site_dir / "modern_image.tif"))
    if mod.ndim == 3 and mod.shape[0] <= 4 and mod.shape[2] > 4:
        mod = np.transpose(mod[:3], (1, 2, 0))
    elif mod.ndim == 2:
        mod = np.repeat(mod[:, :, None], 3, axis=2)
    else:
        mod = mod[:, :, :3]
    mod = mod.astype(np.uint8)

    assert kh.shape[:2] == mod.shape[:2], f"Shape mismatch {kh.shape} vs {mod.shape}"
    return kh, mod


def build_valid_mask(kh: np.ndarray, mod: np.ndarray, erode_px: int = 20) -> np.ndarray:
    """Strictly exclude NoData black borders outside corridor footprint."""
    valid = (kh > 0) & (mod.max(axis=2) > 0)
    # Close tiny 1-3px dark interior shadow pixels without filling outer NoData
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    valid_u8 = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    if erode_px > 0:
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        valid_u8 = cv2.erode(valid_u8, k_er)
    return valid_u8 > 0


def cdf_match_gray(src: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Histogram-match src grayscale uint8 to ref grayscale uint8 strictly over valid pixels."""
    if not mask.any():
        return src.copy()
    s_vals = src[mask]
    r_vals = ref[mask]
    s_hist = np.bincount(s_vals, minlength=256).astype(np.float64)
    r_hist = np.bincount(r_vals, minlength=256).astype(np.float64)
    s_cdf = np.cumsum(s_hist)
    r_cdf = np.cumsum(r_hist)
    s_cdf /= max(1.0, s_cdf[-1])
    r_cdf /= max(1.0, r_cdf[-1])
    lut = np.interp(s_cdf, r_cdf, np.arange(256)).round().clip(0, 255).astype(np.uint8)
    out = lut[src]
    out[~mask] = 0
    return out


def prepare_pair(kh: np.ndarray, mod: np.ndarray, valid: np.ndarray, mode: str, scale: float):
    h, w = kh.shape[:2]
    if abs(scale - 1.0) > 1e-4:
        nh = max(64, int(round(h * scale)))
        nw = max(64, int(round(w * scale)))
        kh_s = cv2.resize(kh, (nw, nh), interpolation=cv2.INTER_AREA)
        mod_s = cv2.resize(mod, (nw, nh), interpolation=cv2.INTER_AREA)
        val_s = cv2.resize(valid.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        kh_s, mod_s, val_s = kh, mod, valid

    if mode == "direct":
        img_a = np.repeat(kh_s[:, :, None], 3, axis=2)
        img_b = mod_s
    elif mode == "direct_stretch":
        # Gentle 2-98% contrast stretch on KH only (keeps T2 RGB untouched)
        if val_s.any():
            lo, hi = np.percentile(kh_s[val_s], [2, 98])
            if hi > lo + 5:
                ks = np.clip((kh_s.astype(np.float32) - lo) / (hi - lo) * 235.0 + 10.0, 0, 255).astype(np.uint8)
            else:
                ks = kh_s
        else:
            ks = kh_s
        img_a = np.repeat(ks[:, :, None], 3, axis=2)
        img_b = mod_s
    elif mode == "pan_harmonized":
        mod_pan = (
            0.299 * mod_s[:, :, 0].astype(np.float32)
            + 0.587 * mod_s[:, :, 1].astype(np.float32)
            + 0.114 * mod_s[:, :, 2].astype(np.float32)
        ).round().clip(0, 255).astype(np.uint8)
        kh_m = cdf_match_gray(kh_s, mod_pan, val_s)
        img_a = np.repeat(kh_m[:, :, None], 3, axis=2)
        img_b = np.repeat(mod_pan[:, :, None], 3, axis=2)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return img_a, img_b, val_s


def make_blend_weight(win: int = 512) -> np.ndarray:
    y = np.hanning(win + 2)[1:-1].astype(np.float32)
    w = np.outer(y, y)
    return np.clip(w, 0.05, 1.0)


def sliding_positions(length: int, win: int, stride: int):
    if length <= win:
        return [0]
    pos = list(range(0, length - win + 1, stride))
    if pos[-1] != length - win:
        pos.append(length - win)
    return pos


@torch.inference_mode()
def infer_single_site(model, img_a: np.ndarray, img_b: np.ndarray, valid: np.ndarray,
                      win: int = 512, stride: int = 256, batch_size: int = 8, tta: bool = False):
    H, W = img_a.shape[:2]
    pad_h = max(0, win - H)
    pad_w = max(0, win - W)
    if pad_h > 0 or pad_w > 0:
        img_a = np.pad(img_a, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
        img_b = np.pad(img_b, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
        valid_p = np.pad(valid, ((0, pad_h), (0, pad_w)), mode="constant")
    else:
        valid_p = valid

    Hp, Wp = img_a.shape[:2]
    ys = sliding_positions(Hp, win, stride)
    xs = sliding_positions(Wp, win, stride)

    coords = []
    for y0 in ys:
        for x0 in xs:
            if valid_p[y0:y0 + win, x0:x0 + win].sum() >= 512:
                coords.append((y0, x0))

    blend = make_blend_weight(win)
    acc_chg = np.zeros((Hp, Wp), dtype=np.float32)
    acc_dis = np.zeros((Hp, Wp), dtype=np.float32)
    acc_app = np.zeros((Hp, Wp), dtype=np.float32)
    acc_wa = np.zeros((Hp, Wp), dtype=np.float32)
    acc_wb = np.zeros((Hp, Wp), dtype=np.float32)
    acc_w = np.zeros((Hp, Wp), dtype=np.float32)

    for b0 in range(0, len(coords), batch_size):
        batch_coords = coords[b0:b0 + batch_size]
        ta_list, tb_list = [], []
        for y0, x0 in batch_coords:
            ta_list.append(img_a[y0:y0 + win, x0:x0 + win].transpose(2, 0, 1))
            tb_list.append(img_b[y0:y0 + win, x0:x0 + win].transpose(2, 0, 1))
        ta = torch.from_numpy(np.stack(ta_list)).cuda(non_blocking=True).float().div_(255.0)
        tb = torch.from_numpy(np.stack(tb_list)).cuda(non_blocking=True).float().div_(255.0)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ta, tb)
            p_chg = torch.sigmoid(out["logit_chg"].float())
            p_dis = torch.sigmoid(out["logit_dis"].float()) if "logit_dis" in out else p_chg
            p_app = torch.sigmoid(out["logit_app"].float()) if "logit_app" in out else torch.zeros_like(p_chg)
            p_wa = torch.sigmoid(out["wall_logit_A"].float()) if "wall_logit_A" in out else torch.zeros_like(p_chg)
            p_wb = torch.sigmoid(out["wall_logit_B"].float()) if "wall_logit_B" in out else torch.zeros_like(p_chg)

            if tta:
                out_h = model(torch.flip(ta, [3]), torch.flip(tb, [3]))
                p_chg = 0.5 * (p_chg + torch.flip(torch.sigmoid(out_h["logit_chg"].float()), [3]))
                if "logit_dis" in out_h:
                    p_dis = 0.5 * (p_dis + torch.flip(torch.sigmoid(out_h["logit_dis"].float()), [3]))
                    p_app = 0.5 * (p_app + torch.flip(torch.sigmoid(out_h["logit_app"].float()), [3]))
                if "wall_logit_A" in out_h:
                    p_wa = 0.5 * (p_wa + torch.flip(torch.sigmoid(out_h["wall_logit_A"].float()), [3]))
                    p_wb = 0.5 * (p_wb + torch.flip(torch.sigmoid(out_h["wall_logit_B"].float()), [3]))

        p_chg_np = p_chg[:, 0].cpu().numpy()
        p_dis_np = p_dis[:, 0].cpu().numpy()
        p_app_np = p_app[:, 0].cpu().numpy()
        p_wa_np = p_wa[:, 0].cpu().numpy()
        p_wb_np = p_wb[:, 0].cpu().numpy()

        for j, (y0, x0) in enumerate(batch_coords):
            acc_chg[y0:y0 + win, x0:x0 + win] += p_chg_np[j] * blend
            acc_dis[y0:y0 + win, x0:x0 + win] += p_dis_np[j] * blend
            acc_app[y0:y0 + win, x0:x0 + win] += p_app_np[j] * blend
            acc_wa[y0:y0 + win, x0:x0 + win] += p_wa_np[j] * blend
            acc_wb[y0:y0 + win, x0:x0 + win] += p_wb_np[j] * blend
            acc_w[y0:y0 + win, x0:x0 + win] += blend

    denom = np.maximum(acc_w, 1e-6)
    res = {
        "prob_chg": ((acc_chg / denom)[:H, :W] * valid),
        "prob_dis": ((acc_dis / denom)[:H, :W] * valid),
        "prob_app": ((acc_app / denom)[:H, :W] * valid),
        "prob_wa": ((acc_wa / denom)[:H, :W] * valid),
        "prob_wb": ((acc_wb / denom)[:H, :W] * valid),
        "n_windows": len(coords),
    }
    return res


def rasterize_lines(lines_px, shape_hw, scale: float, thickness: int = 3) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    for line in lines_px:
        if len(line) < 2:
            continue
        pts = np.round(np.asarray(line, dtype=np.float32) * scale).astype(np.int32)
        cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=thickness)
    return mask > 0


def extract_candidates(site_name: str, res: dict, valid: np.ndarray, geo_meta: dict,
                       scale: float, thr: float = 0.40, min_area_px: int = 40):
    prob = res["prob_chg"]
    H, W = prob.shape
    px_m = 0.26 / scale  # approx meters per pixel at inference scale

    # Distance maps to KH wall and Modern wall (for diagnostic tagging only, never blind masking!)
    kh_lines = geo_meta.get("kh_wall_px", [])
    mod_lines = geo_meta.get("modern_wall_px", [])
    kh_mask = rasterize_lines(kh_lines, (H, W), scale, thickness=max(2, int(round(5 * scale))))
    mod_mask = rasterize_lines(mod_lines, (H, W), scale, thickness=max(2, int(round(5 * scale))))
    dt_kh = ndi.distance_transform_edt(~kh_mask) * px_m if kh_mask.any() else np.full((H, W), 9999.0, np.float32)
    dt_mod = ndi.distance_transform_edt(~mod_mask) * px_m if mod_mask.any() else np.full((H, W), 9999.0, np.float32)

    tf = geo_meta.get("transform")  # Optional [a, b, c, d, e, f] only if user supplies georeferenced imagery
    pts90 = geo_meta.get("confirmed_points_px", [])

    bw = (prob >= thr)
    # Slight close (3x3) to link 1-2px fractured linear detections into coherent corridor candidates
    bw_cc = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(bw_cc, connectivity=8)

    cands = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw_w = int(stats[cid, cv2.CC_STAT_WIDTH])
        bw_h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = (labels[y0:y0 + bw_h, x0:x0 + bw_w] == cid)

        p_sub = prob[y0:y0 + bw_h, x0:x0 + bw_w][sub]
        d_sub = res["prob_dis"][y0:y0 + bw_h, x0:x0 + bw_w][sub]
        a_sub = res["prob_app"][y0:y0 + bw_h, x0:x0 + bw_w][sub]
        wa_sub = res["prob_wa"][y0:y0 + bw_h, x0:x0 + bw_w][sub]
        wb_sub = res["prob_wb"][y0:y0 + bw_h, x0:x0 + bw_w][sub]
        dkh_sub = dt_kh[y0:y0 + bw_h, x0:x0 + bw_w][sub]
        dmod_sub = dt_mod[y0:y0 + bw_h, x0:x0 + bw_w][sub]

        cx_1x = float(centroids[cid][0] / scale)
        cy_1x = float(centroids[cid][1] / scale)
        lon = (tf[0] * cx_1x + tf[1] * cy_1x + tf[2]) if tf else None
        lat = (tf[3] * cx_1x + tf[4] * cy_1x + tf[5]) if tf else None

        # Nearest of the 90 auxiliary reference points (purely informational)
        near_id, near_dist_m = "", 9999.0
        for pt in pts90:
            dist_m = math.hypot(cx_1x - pt["x"], cy_1x - pt["y"]) * 0.26
            if dist_m < near_dist_m:
                near_dist_m = dist_m
                near_id = pt["id"]

        # Approximate corridor length via bbox diagonal & aspect ratio
        diag_m = math.hypot(bw_w, bw_h) * px_m
        area_m2 = area * (px_m ** 2)
        mean_p = float(p_sub.mean())
        max_p = float(p_sub.max())
        mean_dis = float(d_sub.mean())
        mean_app = float(a_sub.mean())
        score = mean_p * math.log1p(area_m2)

        rec = {
            "site": site_name,
            "comp_id": cid,
            "cx_1x": round(cx_1x, 1),
            "cy_1x": round(cy_1x, 1),
            "bbox_1x": [
                int(round(x0 / scale)),
                int(round(y0 / scale)),
                int(round((x0 + bw_w) / scale)),
                int(round((y0 + bw_h) / scale)),
            ],
            "area_px": area,
            "area_m2": round(area_m2, 1),
            "span_m": round(diag_m, 1),
            "mean_prob": round(mean_p, 4),
            "max_prob": round(max_p, 4),
            "mean_dis": round(mean_dis, 4),
            "mean_app": round(mean_app, 4),
            "mean_wa": round(float(wa_sub.mean()), 4),
            "mean_wb": round(float(wb_sub.mean()), 4),
            "polarity": "disappear" if mean_dis >= mean_app else "appear",
            "min_dist_kh_m": round(float(dkh_sub.min()), 1),
            "min_dist_mod_m": round(float(dmod_sub.min()), 1),
            "med_dist_kh_m": round(float(np.median(dkh_sub)), 1),
            "med_dist_mod_m": round(float(np.median(dmod_sub)), 1),
            "on_wall_30m": bool(min(float(dkh_sub.min()), float(dmod_sub.min())) <= 30.0),
            "nearest_90pt_id": near_id,
            "nearest_90pt_dist_m": round(near_dist_m, 1),
            "score": round(score, 3),
        }
        if lon is not None and lat is not None:
            rec["lon"] = round(lon, 6)
            rec["lat"] = round(lat, 6)
        cands.append(rec)

    cands.sort(key=lambda d: d["score"], reverse=True)

    # Per-site diagnostics
    val_px = int(valid.sum())
    chg05 = int((prob >= 0.50).sum())
    chg04 = int((prob >= 0.40).sum())
    chg03 = int((prob >= 0.30).sum())
    wa_on_kh = float(res["prob_wa"][kh_mask & valid].mean()) if (kh_mask & valid).any() else float("nan")
    wb_on_mod = float(res["prob_wb"][mod_mask & valid].mean()) if (mod_mask & valid).any() else float("nan")

    # Check how many auxiliary 90 points have a detection within 30m (reference only)
    hits_30m = 0
    for pt in pts90:
        px_x = int(round(pt["x"] * scale))
        px_y = int(round(pt["y"] * scale))
        rad = int(round(30.0 / px_m))
        y1, y2 = max(0, px_y - rad), min(H, px_y + rad + 1)
        x1, x2 = max(0, px_x - rad), min(W, px_x + rad + 1)
        if y2 > y1 and x2 > x1 and (prob[y1:y2, x1:x2] >= thr).sum() >= 15:
            hits_30m += 1

    site_stat = {
        "site": site_name,
        "H_inf": H,
        "W_inf": W,
        "n_windows": res["n_windows"],
        "valid_km2": round(val_px * (px_m ** 2) / 1e6, 3),
        "chg_pct_05": round(100.0 * chg05 / max(1, val_px), 4),
        "chg_pct_04": round(100.0 * chg04 / max(1, val_px), 4),
        "chg_pct_03": round(100.0 * chg03 / max(1, val_px), 4),
        "n_cand_all": len(cands),
        "n_cand_wall30m": sum(1 for c in cands if c["on_wall_30m"]),
        "n_cand_dis": sum(1 for c in cands if c["polarity"] == "disappear"),
        "n_cand_app": sum(1 for c in cands if c["polarity"] == "appear"),
        "wa_on_kh_wall": round(wa_on_kh, 4) if not math.isnan(wa_on_kh) else None,
        "wb_on_mod_wall": round(wb_on_mod, 4) if not math.isnan(wb_on_mod) else None,
        "ref90_n": len(pts90),
        "ref90_hits_30m": hits_30m,
    }
    return site_stat, cands


def _load_site_meta(sdir: Path) -> dict:
    """Load coordinate-free pixel-space metadata (supports both open-source KH23 and legacy geo_meta.json)."""
    legacy = sdir / "geo_meta.json"
    if legacy.is_file():
        return json.loads(legacy.read_text("utf-8"))

    meta = {}
    meta_p = sdir / "meta.json"
    if meta_p.is_file():
        meta.update(json.loads(meta_p.read_text("utf-8")))
    for key, fname in (("kh_wall_px", "kh_wall_px.json"), ("modern_wall_px", "modern_wall_px.json")):
        fp = sdir / fname
        if fp.is_file():
            obj = json.loads(fp.read_text("utf-8"))
            meta[key] = obj.get("lines_px", []) if isinstance(obj, dict) else obj
    meta.setdefault("kh_wall_px", [])
    meta.setdefault("modern_wall_px", [])
    meta.setdefault("confirmed_points_px", [])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="./data/GW3633_KH23_v1.0/KH23")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", choices=("direct", "direct_stretch", "pan_harmonized"), default="pan_harmonized")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--thr", type=float, default=0.40)
    ap.add_argument("--min_area_px", type=int, default=40)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--save_npz", action="store_true")
    ap.add_argument("--sites", nargs="*", default=None, help="Optional site prefixes like 01 02 10")
    args = ap.parse_args()

    t_all = time.time()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    dino_dir, hf_dir = resolve_dinov3_and_hfdeps()
    model = WallTopoCD(
        dinov3_dir=dino_dir,
        hfdeps_dir=hf_dir,
        use_ab_labels=True,
        unfreeze_last_n=0,
        dino_img_size=512,
        bsc_radius=2,
    ).cuda()
    ck = load_ckpt(Path(args.ckpt), map_location="cuda")
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded ckpt {args.ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    model.eval()

    data_root = Path(args.data_root)
    sites_root = data_root / "sites" if (data_root / "sites").is_dir() else data_root
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_npz:
        (out_dir / "maps").mkdir(exist_ok=True)

    site_dirs = sorted([d for d in sites_root.iterdir() if d.is_dir() and d.name[:2].isdigit()])
    if args.sites:
        site_dirs = [d for d in site_dirs if any(d.name.startswith(p) for p in args.sites)]

    all_stats = []
    all_cands = []

    for idx, sdir in enumerate(site_dirs, 1):
        t0 = time.time()
        kh, mod = read_site_images(sdir)
        valid_1x = build_valid_mask(kh, mod, erode_px=24)
        img_a, img_b, valid_s = prepare_pair(kh, mod, valid_1x, args.mode, args.scale)
        res = infer_single_site(
            model, img_a, img_b, valid_s,
            win=512, stride=args.stride, batch_size=args.batch_size, tta=args.tta,
        )
        geo_meta = _load_site_meta(sdir)
        stat, cands = extract_candidates(
            sdir.name, res, valid_s, geo_meta,
            scale=args.scale, thr=args.thr, min_area_px=args.min_area_px,
        )
        all_stats.append(stat)
        all_cands.extend(cands)

        if args.save_npz:
            np.savez_compressed(
                out_dir / "maps" / f"{sdir.name}.npz",
                prob_chg=(res["prob_chg"] * 255.0).round().clip(0, 255).astype(np.uint8),
                prob_dis=(res["prob_dis"] * 255.0).round().clip(0, 255).astype(np.uint8),
                prob_app=(res["prob_app"] * 255.0).round().clip(0, 255).astype(np.uint8),
                prob_wa=(res["prob_wa"] * 255.0).round().clip(0, 255).astype(np.uint8),
                prob_wb=(res["prob_wb"] * 255.0).round().clip(0, 255).astype(np.uint8),
            )

        dt = time.time() - t0
        print(
            f"[{idx:02d}/{len(site_dirs)}] {sdir.name[:24]:24s} ({dt:4.1f}s, {res['n_windows']:3d} win) | "
            f"chg04={stat['chg_pct_04']:.3f}% cands={stat['n_cand_all']:3d} (wall30m={stat['n_cand_wall30m']:2d}) | "
            f"wa={stat['wa_on_kh_wall']} wb={stat['wb_on_mod_wall']} | ref90={stat['ref90_hits_30m']}/{stat['ref90_n']}",
            flush=True,
        )

    # Save CSV summary & JSON candidates
    with open(out_dir / "site_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_stats[0].keys()))
        writer.writeheader()
        writer.writerows(all_stats)

    all_cands.sort(key=lambda d: d["score"], reverse=True)
    (out_dir / "candidates.json").write_text(json.dumps(all_cands, ensure_ascii=False, indent=2), encoding="utf-8")

    tot_hits = sum(s["ref90_hits_30m"] for s in all_stats)
    tot_90 = sum(s["ref90_n"] for s in all_stats)
    tot_cands = sum(s["n_cand_all"] for s in all_stats)
    tot_wall_cands = sum(s["n_cand_wall30m"] for s in all_stats)
    mean_chg04 = float(np.mean([s["chg_pct_04"] for s in all_stats]))
    wa_vals = [s["wa_on_kh_wall"] for s in all_stats if s["wa_on_kh_wall"] is not None]
    wb_vals = [s["wb_on_mod_wall"] for s in all_stats if s["wb_on_mod_wall"] is not None]

    overall = {
        "ckpt": str(args.ckpt),
        "mode": args.mode,
        "scale": args.scale,
        "thr": args.thr,
        "tta": args.tta,
        "n_sites": len(all_stats),
        "mean_chg_pct_04": round(mean_chg04, 4),
        "total_candidates": tot_cands,
        "total_wall30m_candidates": tot_wall_cands,
        "mean_wa_on_kh_wall": round(float(np.mean(wa_vals)), 4) if wa_vals else None,
        "mean_wb_on_mod_wall": round(float(np.mean(wb_vals)), 4) if wb_vals else None,
        "ref90_hits_30m": f"{tot_hits}/{tot_90}",
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (out_dir / "overall.json").write_text(json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8")
    print("OVERALL:", json.dumps(overall, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
