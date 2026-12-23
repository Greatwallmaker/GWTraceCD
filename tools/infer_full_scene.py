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
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from walltopocd.models import WallTopoCD


def make_hann_2d(win: int = 512) -> np.ndarray:
    h1 = np.hanning(win).astype(np.float32)
    w2 = np.outer(h1, h1)
    return np.clip(w2, 1e-3, 1.0)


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


@torch.no_grad()
def run_sliding_inference(model, img_a: np.ndarray, img_b: np.ndarray, win: int = 512, stride: int = 256, device="cuda"):
    H, W = img_a.shape[:2]
    pad_h = max(0, win - H)
    pad_w = max(0, win - W)
    if pad_h > 0 or pad_w > 0:
        img_a = np.pad(img_a, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        img_b = np.pad(img_b, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    Hp, Wp = img_a.shape[:2]

    ys = list(range(0, max(1, Hp - win + 1), stride))
    xs = list(range(0, max(1, Wp - win + 1), stride))
    if ys[-1] != Hp - win:
        ys.append(Hp - win)
    if xs[-1] != Wp - win:
        xs.append(Wp - win)

    hann = make_hann_2d(win)
    acc_chg = np.zeros((Hp, Wp), dtype=np.float32)
    acc_dis = np.zeros((Hp, Wp), dtype=np.float32)
    acc_app = np.zeros((Hp, Wp), dtype=np.float32)
    acc_w = np.zeros((Hp, Wp), dtype=np.float32)

    for y0 in ys:
        for x0 in xs:
            pa = torch.from_numpy(img_a[y0:y0 + win, x0:x0 + win]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            pb = torch.from_numpy(img_b[y0:y0 + win, x0:x0 + win]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(pa, pb)
            pc = torch.sigmoid(out["logit_chg"])[0, 0].float().cpu().numpy()
            acc_chg[y0:y0 + win, x0:x0 + win] += pc * hann
            if "logit_dis" in out and "logit_app" in out:
                pd = torch.sigmoid(out["logit_dis"])[0, 0].float().cpu().numpy()
                pp = torch.sigmoid(out["logit_app"])[0, 0].float().cpu().numpy()
                acc_dis[y0:y0 + win, x0:x0 + win] += pd * hann
                acc_app[y0:y0 + win, x0:x0 + win] += pp * hann
            acc_w[y0:y0 + win, x0:x0 + win] += hann

    w_safe = np.maximum(acc_w, 1e-6)
    return (acc_chg / w_safe)[:H, :W], (acc_dis / w_safe)[:H, :W], (acc_app / w_safe)[:H, :W]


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
    ap.add_argument("--threshold", type=float, default=0.5)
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

    p_chg, p_dis, p_app = run_sliding_inference(model, img_a, img_b, args.win, args.stride, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray((p_chg >= args.threshold).astype(np.uint8) * 255).save(args.out_dir / "change_mask.png")
    Image.fromarray((p_chg * 255).clip(0, 255).astype(np.uint8)).save(args.out_dir / "prob_change.png")
    Image.fromarray((p_dis * 255).clip(0, 255).astype(np.uint8)).save(args.out_dir / "prob_disappear_Pc1.png")
    Image.fromarray((p_app * 255).clip(0, 255).astype(np.uint8)).save(args.out_dir / "prob_appear_Pc2.png")
    frac = 100.0 * float((p_chg >= args.threshold).mean())
    print(f"[DONE] Saved predictions to {args.out_dir} | Flagged change pixels: {frac:.3f}%")


if __name__ == "__main__":
    main()
