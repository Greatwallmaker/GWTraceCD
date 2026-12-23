"""Streaming 2D Hann-Windowed Full-Scene Corridor Inference for WallTopoCD.

Performs overlapping 512x512 sliding-window inference (default stride 256 px) with 2D Hann
probability blending on co-registered bitemporal corridor orthophotos, outputting unified change
probability maps (`P_c`) as well as Pre-Fusion disappearance (`P_c^1`) and Post-Fusion
appearance (`P_c^2`) probability maps.

Usage:
    python tools/infer_full_scene.py \
        --img_t1 path/to/t1.tif \
        --img_t2 path/to/t2.tif \
        --ckpt path/to/walltopocd_best.pt \
        --backbone_dir /path/to/dinov3-vitl16-pretrain-sat493m \
        --out_dir outputs/corridor_pred
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
import tifffile
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from walltopocd.models import WallTopoCD


def make_hann_2d(win: int = 512) -> np.ndarray:
    h1 = np.hanning(win).astype(np.float32)
    return np.maximum(np.outer(h1, h1), 0.05)


def read_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
        if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[2] > 4:
            arr = np.transpose(arr[:3], (1, 2, 0))
        elif arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        else:
            arr = arr[:, :, :3]
        return arr.astype(np.uint8)
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _select_amp_dtype(device: torch.device):
    if device.type != "cuda":
        return None
    ver = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    if torch.cuda.is_bf16_supported() and ver >= (2, 2):
        return torch.bfloat16
    return torch.float16


@torch.inference_mode()
def run_sliding_inference(
    model,
    img_a: np.ndarray,
    img_b: np.ndarray,
    win: int = 512,
    stride: int = 256,
    device="cuda",
    batch_size: int = 4,
    valid_mask: np.ndarray | None = None,
):
    device = torch.device(device)
    H, W = img_a.shape[:2]
    valid = (
        valid_mask.astype(bool)
        if valid_mask is not None
        else ((img_a.max(axis=2) > 3) & (img_b.max(axis=2) > 3))
    )
    pad_h = max(0, win - H)
    pad_w = max(0, win - W)
    if pad_h > 0 or pad_w > 0:
        img_a = np.pad(img_a, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        img_b = np.pad(img_b, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        valid_p = np.pad(valid, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    else:
        valid_p = valid
    Hp, Wp = img_a.shape[:2]

    ys = list(range(0, max(1, Hp - win + 1), stride))
    xs = list(range(0, max(1, Wp - win + 1), stride))
    if ys[-1] != Hp - win:
        ys.append(Hp - win)
    if xs[-1] != Wp - win:
        xs.append(Wp - win)

    coords = [(y0, x0) for y0 in ys for x0 in xs if int(valid_p[y0:y0 + win, x0:x0 + win].sum()) >= 512]
    if not coords:
        coords = [(y0, x0) for y0 in ys for x0 in xs]

    hann = make_hann_2d(win)
    acc_chg = np.zeros((Hp, Wp), dtype=np.float32)
    acc_dis = np.zeros((Hp, Wp), dtype=np.float32)
    acc_app = np.zeros((Hp, Wp), dtype=np.float32)
    acc_w = np.zeros((Hp, Wp), dtype=np.float32)

    for b0 in range(0, len(coords), max(1, batch_size)):
        chunk = coords[b0:b0 + max(1, batch_size)]
        pa = torch.stack([
            torch.from_numpy(img_a[y0:y0 + win, x0:x0 + win].transpose(2, 0, 1).copy()).float().div_(255.0)
            for y0, x0 in chunk
        ], dim=0).to(device, non_blocking=(device.type == "cuda"))
        pb = torch.stack([
            torch.from_numpy(img_b[y0:y0 + win, x0:x0 + win].transpose(2, 0, 1).copy()).float().div_(255.0)
            for y0, x0 in chunk
        ], dim=0).to(device, non_blocking=(device.type == "cuda"))
        amp_dtype = _select_amp_dtype(device)
        if amp_dtype is not None:
            with torch.autocast("cuda", dtype=amp_dtype):
                out = model(pa, pb)
        else:
            out = model(pa, pb)
        pc_b = torch.sigmoid(out["logit_chg"].float())[:, 0].cpu().numpy()
        has_dir = ("logit_dis" in out) and ("logit_app" in out)
        pd_b = torch.sigmoid(out["logit_dis"].float())[:, 0].cpu().numpy() if has_dir else None
        pp_b = torch.sigmoid(out["logit_app"].float())[:, 0].cpu().numpy() if has_dir else None
        for idx, (y0, x0) in enumerate(chunk):
            acc_chg[y0:y0 + win, x0:x0 + win] += pc_b[idx] * hann
            if has_dir:
                acc_dis[y0:y0 + win, x0:x0 + win] += pd_b[idx] * hann
                acc_app[y0:y0 + win, x0:x0 + win] += pp_b[idx] * hann
            acc_w[y0:y0 + win, x0:x0 + win] += hann

    w_safe = np.maximum(acc_w, 1e-6)
    vf = valid.astype(np.float32)
    p_chg = np.clip((acc_chg / w_safe)[:H, :W] * vf, 0.0, 1.0)
    p_dis = np.clip((acc_dis / w_safe)[:H, :W] * vf, 0.0, 1.0)
    p_app = np.clip((acc_app / w_safe)[:H, :W] * vf, 0.0, 1.0)
    return p_chg, p_dis, p_app


def evaluate_full_scene_blocks(
    prob: np.ndarray,
    gt_mask: np.ndarray,
    valid: np.ndarray,
    thr: float = 0.5,
    blk: int = 256,
    gt_min: int = 40,
    rec_thr: float = 0.35,
    fp_min: int = 200,
) -> dict:
    """Block-level (256x256) and 4-px Relax-F1 corridor evaluator matching manuscript Table 4."""
    struct = ndimage.generate_binary_structure(2, 2)
    gt = (gt_mask > 127) & valid
    pred = (prob >= thr) & valid
    gt_d4 = ndimage.binary_dilation(gt, structure=struct, iterations=4)
    p_d4 = ndimage.binary_dilation(pred, structure=struct, iterations=4)
    tp_p = int((pred & gt_d4).sum())
    tp_r = int((gt & p_d4).sum())
    p_px, g_px = int(pred.sum()), int(gt.sum())
    r_prec = tp_p / max(p_px, 1)
    r_rec = tp_r / max(g_px, 1)
    rf1 = 2.0 * r_prec * r_rec / max(r_prec + r_rec, 1e-8)

    H, W = gt.shape
    tp = fp = fn = 0
    for y in range(0, H, blk):
        for x in range(0, W, blk):
            v = valid[y:y + blk, x:x + blk]
            if int(v.sum()) < blk * blk * 0.05:
                continue
            gb = gt[y:y + blk, x:x + blk] & v
            pb = pred[y:y + blk, x:x + blk] & v
            if int(gb.sum()) >= gt_min:
                pb_d8 = ndimage.binary_dilation(pb, structure=struct, iterations=8)
                if int((gb & pb_d8).sum()) / max(int(gb.sum()), 1) >= rec_thr:
                    tp += 1
                else:
                    fn += 1
            elif int(pb.sum()) >= fp_min:
                fp += 1
    bp = tp / max(tp + fp, 1)
    br = tp / max(tp + fn, 1)
    bf1 = 2.0 * bp * br / max(bp + br, 1e-8)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "block_precision": bp, "block_recall": br, "block_f1": bf1,
        "relax_f1": rf1,
    }


def load_checkpoint_into_model(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    """Load training/EMA checkpoint dict into WallTopoCD, failing loudly if decoder weights are missing."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        sd = (
            ckpt.get("model")
            or ckpt.get("ema_state_dict")
            or ckpt.get("model_state_dict")
            or ckpt.get("state_dict")
            or ckpt
        )
    else:
        sd = ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    critical_missing = [k for k in missing if not k.startswith("backbone.")]
    if critical_missing:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} did not load {len(critical_missing)} decoder parameters "
            f"(e.g. {critical_missing[:5]}). Verify checkpoint format and --change_only setting."
        )
    return missing, unexpected


def main():
    ap = argparse.ArgumentParser(description="Sliding-window 2D Hann-blended corridor inference for WallTopoCD.")
    ap.add_argument("--img_t1", type=Path, required=True)
    ap.add_argument("--img_t2", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--backbone_type", type=str, default="dinov3_sat", choices=("dinov3_sat", "dinov3_lvd", "sam3", "dummy"))
    ap.add_argument("--backbone_dir", type=str, default=os.environ.get("WALLTOPOCD_DINOV3_SAT_DIR", ""))
    ap.add_argument("--out_dir", type=Path, default=Path("outputs/corridor_pred"))
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--gt_mask", type=Path, default=None, help="Optional binary reference change mask (>127=change) for 256x256 block-level evaluation.")
    ap.add_argument("--no_valid_filter", action="store_true", help="Disable valid overlap masking (default filters out black NoData pixels where max(RGB)<=3).")
    ap.add_argument("--change_only", action="store_true", help="Load a Change-only (BCD-only) checkpoint without single-date wall heads.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WallTopoCD(
        dinov3_dir=args.backbone_dir or None,
        backbone_type=args.backbone_type,
        use_ab_labels=(not args.change_only),
    ).to(device).eval()
    missing, unexpected = load_checkpoint_into_model(model, args.ckpt, device)
    print(f"[INFO] Loaded checkpoint {args.ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")

    img_a = read_rgb(args.img_t1)
    img_b = read_rgb(args.img_t2)
    assert img_a.shape[:2] == img_b.shape[:2], f"Shape mismatch: {img_a.shape} vs {img_b.shape}"

    valid = (
        np.ones(img_a.shape[:2], dtype=bool)
        if args.no_valid_filter
        else ((img_a.max(axis=2) > 3) & (img_b.max(axis=2) > 3))
    )
    p_chg, p_dis, p_app = run_sliding_inference(
        model, img_a, img_b, args.win, args.stride, device, batch_size=args.batch_size, valid_mask=valid
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_chg_u8 = np.clip(np.round(p_chg * 255.0), 0, 255).astype(np.uint8)
    p_dis_u8 = np.clip(np.round(p_dis * 255.0), 0, 255).astype(np.uint8)
    p_app_u8 = np.clip(np.round(p_app * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray((p_chg >= args.threshold).astype(np.uint8) * 255).save(args.out_dir / "change_mask.png")
    Image.fromarray(p_chg_u8).save(args.out_dir / "prob_change.png")
    Image.fromarray(p_dis_u8).save(args.out_dir / "prob_disappear_Pc1.png")
    Image.fromarray(p_app_u8).save(args.out_dir / "prob_appear_Pc2.png")
    denom = max(int(valid.sum()), 1)
    frac = 100.0 * float(((p_chg >= args.threshold) & valid).sum()) / denom
    print(f"[DONE] Saved predictions to {args.out_dir} | Flagged valid pixels: {frac:.3f}%")
    if args.gt_mask is not None:
        gt_arr = np.asarray(Image.open(args.gt_mask).convert("L"), dtype=np.uint8)
        m = evaluate_full_scene_blocks(p_chg_u8.astype(np.float32) / 255.0, gt_arr, valid, thr=args.threshold)
        print(
            f"[EVAL] Blocks TP={m['tp']} FP={m['fp']} FN={m['fn']} | "
            f"P={m['block_precision']:.3f} R={m['block_recall']:.3f} F1={m['block_f1']:.3f} | "
            f"Relax-F1={m['relax_f1']:.3f}"
        )


if __name__ == "__main__":
    main()
