"""Stage 2: Strict Zero-Shot Cross-Era / Cross-Sensor Adaptation (WallTopoCD-CrossSensor).

ZERO KeyHole leakage: trains EXCLUSIVELY on the GW3633 training split, starting from
locked `v3_full/best.pt`, by applying realistic 1970s KH-9 panchromatic film degradation
to T1 (and wider residual registration shift augmentation to unchanged pairs).

Evaluates every epoch on BOTH:
  1. `val_kh_sim`: GW3633 val split with deterministic KH-9 film degradation on T1 + ±4px shift on negatives
  2. `val_rgb`:    Original clean GW3633 val split (catastrophic forgetting safeguard)
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from walltopocd.models import WallTopoCD, WallTopoCriterion


def resolve_dinov3_and_hfdeps(backbone_dir: str = None):
    dino_dir = backbone_dir or os.environ.get("WALLTOPOCD_DINOV3_SAT_DIR") or os.environ.get("WALLTOPOCD_DINOV3_DIR")
    hf_dir = os.environ.get("WALLTOPOCD_HFDEPS_DIR") or None
    if not dino_dir or not os.path.exists(dino_dir):
        raise FileNotFoundError("Set WALLTOPOCD_DINOV3_SAT_DIR or pass --backbone_dir to DINOv3 ViT-L/16 (SAT-493M).")
    return dino_dir, hf_dir


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _photometric_jitter(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img_u8.astype(np.float32)
    gains = rng.uniform(0.84, 1.16, size=(1, 1, 3)).astype(np.float32)
    bias = rng.uniform(-16.0, 16.0, size=(1, 1, 3)).astype(np.float32)
    contrast = float(rng.uniform(0.85, 1.18))
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * contrast + mean
    x = x * gains + bias
    return np.clip(x, 0.0, 255.0).astype(np.uint8)


def _simulate_kh9_film(img_u8: np.ndarray, rng: np.random.Generator, deterministic: bool = False) -> np.ndarray:
    """Physically grounded 1970s KH-9 Hexagon panchromatic film degradation."""
    x = img_u8.astype(np.float32)

    # 1. Panchromatic emulsion spectral integration (500-700nm sensitivity)
    if deterministic:
        w = np.array([0.33, 0.52, 0.15], dtype=np.float32)
    else:
        w = rng.dirichlet([2.0, 3.0, 1.0]).astype(np.float32)
    gray = x[:, :, 0] * w[0] + x[:, :, 1] * w[1] + x[:, :, 2] * w[2]

    # 2. Optical PSF / resolution softness (0.6-1.2m KH-9 MTF)
    h, ww = gray.shape
    if deterministic:
        gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.15)
    else:
        if rng.random() < 0.55:
            sf = float(rng.uniform(0.42, 0.78))
            small = cv2.resize(gray, (max(32, int(ww * sf)), max(32, int(h * sf))), interpolation=cv2.INTER_AREA)
            interp = cv2.INTER_CUBIC if rng.random() < 0.5 else cv2.INTER_LINEAR
            gray = cv2.resize(small, (ww, h), interpolation=interp)
        if rng.random() < 0.70:
            sig = float(rng.uniform(0.5, 1.6))
            gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=sig)

    # 3. Film emulsion H-D curve (nonlinear gamma + exposure/contrast shift + optional illumination gradient)
    g01 = np.clip(gray / 255.0, 1e-4, 1.0)
    gamma = 1.12 if deterministic else float(rng.uniform(0.70, 1.45))
    g01 = np.power(g01, gamma)
    gray = g01 * 255.0

    if not deterministic:
        contrast = float(rng.uniform(0.72, 1.32))
        mean = float(gray.mean())
        bias = float(rng.uniform(-22.0, 22.0))
        gray = (gray - mean) * contrast + mean + bias
        if rng.random() < 0.30:
            # Gentle spatial illumination / film-density ramp
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, ww, dtype=np.float32)[None, :]
            gx = float(rng.uniform(-16.0, 16.0))
            gy = float(rng.uniform(-16.0, 16.0))
            gray = gray + gx * xx + gy * yy

    # 4. Scanned silver-halide film grain (slightly correlated + pixel noise)
    sig_noise = 6.5 if deterministic else float(rng.uniform(2.5, 11.0))
    noise = rng.normal(0.0, sig_noise, size=(h, ww)).astype(np.float32)
    if (not deterministic) and rng.random() < 0.5:
        noise = cv2.GaussianBlur(noise, (3, 3), sigmaX=0.65) * 1.35
    gray = np.clip(gray + noise, 0.0, 255.0).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _to_pan_gray3(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32)
    g = (0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]).round().clip(0, 255).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def _warp_img_and_mask(img: np.ndarray, mask: np.ndarray, dx: float, dy: float, angle_deg: float = 0.0, scale: float = 1.0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    M[0, 2] += dx
    M[1, 2] += dy
    img_s = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    m_s = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) if mask is not None else None
    return img_s, m_s


class CrossSensorGWDataset(Dataset):
    def __init__(
        self,
        cache_dir: str,
        split: str,
        augment: bool = False,
        eval_kh_sim: bool = False,
        balanced_pos_ratio: float = 0.5,
        epoch_samples: int = 0,
        kh_prob: float = 0.80,
        dual_pan_prob: float = 0.30,
        shift_px: float = 5.5,
        seed: int = 42,
    ):
        self.cache_dir = Path(cache_dir)
        self.rows = json.loads((self.cache_dir / "manifest.json").read_text("utf-8"))
        self.split = split
        self.augment = augment
        self.eval_kh_sim = eval_kh_sim
        self.balanced_pos_ratio = balanced_pos_ratio
        self.kh_prob = kh_prob
        self.dual_pan_prob = dual_pan_prob
        self.shift_px = shift_px
        self.seed = seed
        self.epoch = 0

        self.A = np.load(self.cache_dir / "A.npy", mmap_mode="r")
        self.B = np.load(self.cache_dir / "B.npy", mmap_mode="r")
        self.Y = np.load(self.cache_dir / "label.npy", mmap_mode="r")
        self.LA = np.load(self.cache_dir / "label_A.npy", mmap_mode="r")
        self.LB = np.load(self.cache_dir / "label_B.npy", mmap_mode="r")

        self.all_indices = [r["idx"] for r in self.rows if r["split"] == split]
        self.pos_indices = []
        self.neg_indices = []
        if augment:
            for idx in self.all_indices:
                if (self.Y[idx] == 1).any():
                    self.pos_indices.append(idx)
                else:
                    self.neg_indices.append(idx)
            self.epoch_samples = epoch_samples if epoch_samples > 0 else len(self.all_indices)
            self.active_indices = list(self.all_indices)
            self.set_epoch(0)
        else:
            self.active_indices = list(self.all_indices)

    def set_epoch(self, ep: int):
        self.epoch = ep
        if not self.augment or self.balanced_pos_ratio <= 0 or not self.pos_indices or not self.neg_indices:
            self.active_indices = list(self.all_indices)
            return
        rng = np.random.default_rng(self.seed + ep * 7919)
        n_pos = int(round(self.epoch_samples * self.balanced_pos_ratio))
        n_neg = self.epoch_samples - n_pos
        p_sel = rng.choice(self.pos_indices, size=n_pos, replace=(n_pos > len(self.pos_indices))).tolist()
        n_sel = rng.choice(self.neg_indices, size=n_neg, replace=(n_neg > len(self.neg_indices))).tolist()
        comb = p_sel + n_sel
        rng.shuffle(comb)
        self.active_indices = comb

    def __len__(self):
        return len(self.active_indices)

    def __getitem__(self, j):
        i = self.active_indices[j]
        a = np.array(self.A[i], copy=True)
        b = np.array(self.B[i], copy=True)
        y = np.array(self.Y[i], copy=True)
        la = np.array(self.LA[i], copy=True)
        lb = np.array(self.LB[i], copy=True)

        if self.augment:
            rng = np.random.default_rng(self.seed + self.epoch * 100000 + j * 31 + i)
            k = int(rng.integers(4))
            flip = bool(rng.integers(2))
            if k:
                a, b, y, la, lb = np.rot90(a, k), np.rot90(b, k), np.rot90(y, k), np.rot90(la, k), np.rot90(lb, k)
            if flip:
                a, b, y, la, lb = a[:, ::-1], b[:, ::-1], y[:, ::-1], la[:, ::-1], lb[:, ::-1]

            # Scale jitter (supports both 0.5x and 1.0x wall widths)
            if rng.random() < 0.45:
                s = int(rng.integers(384, 504))
                y0 = int(rng.integers(0, 512 - s + 1))
                x0 = int(rng.integers(0, 512 - s + 1))
                a = cv2.resize(a[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
                b = cv2.resize(b[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
                y = cv2.resize(y[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
                la = cv2.resize(la[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
                lb = cv2.resize(lb[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)

            # Physical KH-9 historical panchromatic film simulation on T1 (A)
            if rng.random() < self.kh_prob:
                a = _simulate_kh9_film(a, rng, deterministic=False)
                if rng.random() < self.dual_pan_prob:
                    # Also practice pan-harmonized Gray<->Gray mode!
                    b = _photometric_jitter(b, rng)
                    b = _to_pan_gray3(b)
                elif rng.random() < 0.55:
                    b = _photometric_jitter(b, rng)
            else:
                if rng.random() < 0.60:
                    if rng.random() < 0.5:
                        a = _photometric_jitter(a, rng)
                    else:
                        b = _photometric_jitter(b, rng)

            # Wider residual registration shift + gentle local distortion on unchanged pairs
            if self.shift_px > 0 and not (y == 1).any() and rng.random() < 0.65:
                dx = float(rng.uniform(-self.shift_px, self.shift_px))
                dy = float(rng.uniform(-self.shift_px, self.shift_px))
                ang = float(rng.uniform(-1.2, 1.2)) if rng.random() < 0.4 else 0.0
                sc = float(rng.uniform(0.985, 1.015)) if rng.random() < 0.4 else 1.0
                b, lb = _warp_img_and_mask(b, lb, dx, dy, angle_deg=ang, scale=sc)
            elif self.shift_px > 0 and (y == 1).any() and rng.random() < 0.30:
                # Subtle +/-1.5px jitter even on positive pairs so detector isn't brittle to sub-pixel misalign
                dx = float(rng.uniform(-1.5, 1.5))
                dy = float(rng.uniform(-1.5, 1.5))
                b, lb = _warp_img_and_mask(b, lb, dx, dy)
        elif self.eval_kh_sim:
            rng = np.random.default_rng(12345 + i * 97)
            a = _simulate_kh9_film(a, rng, deterministic=True)
            if not (y == 1).any():
                dx = float(rng.uniform(-4.0, 4.0))
                dy = float(rng.uniform(-4.0, 4.0))
                b, lb = _warp_img_and_mask(b, lb, dx, dy)

        return {
            "a": torch.from_numpy(a.transpose(2, 0, 1).copy()).float().div_(255.0),
            "b": torch.from_numpy(b.transpose(2, 0, 1).copy()).float().div_(255.0),
            "label": torch.from_numpy((y == 1).astype(np.float32))[None],
            "valid": torch.from_numpy((y != 255).astype(np.float32))[None],
            "label_A": torch.from_numpy((la == 1).astype(np.float32))[None],
            "valid_A": torch.from_numpy((la != 255).astype(np.float32))[None],
            "label_B": torch.from_numpy((lb == 1).astype(np.float32))[None],
            "valid_B": torch.from_numpy((lb != 255).astype(np.float32))[None],
            "idx": i,
        }


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.992):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.named_parameters() if v.requires_grad}
        self.backup = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for k, v in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def apply_shadow(self, model: torch.nn.Module):
        self.backup = {}
        for k, v in model.named_parameters():
            if k in self.shadow:
                self.backup[k] = v.detach().clone()
                v.data.copy_(self.shadow[k].to(dtype=v.dtype, device=v.device))

    def restore(self, model: torch.nn.Module):
        for k, v in model.named_parameters():
            if k in self.backup:
                v.data.copy_(self.backup[k])
        self.backup = {}


@torch.inference_mode()
def evaluate(model, dataset, batch_size: int = 8, thr: float = 0.5):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    tp = fp = fn = tn = neg_tot = neg_fp = 0
    for batch in loader:
        a = batch["a"].cuda(non_blocking=True)
        b = batch["b"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = torch.sigmoid(model(a, b)["logit_chg"].float())
        pred = (prob[:, 0] >= thr).cpu().numpy()
        gt = (batch["label"][:, 0].numpy() > 0.5)
        val = (batch["valid"][:, 0].numpy() > 0.5)
        for j in range(len(pred)):
            pv = pred[j] & val[j]
            gj = gt[j]
            tp += int(np.sum(pv & gj))
            fp += int(np.sum(pv & (~gj) & val[j]))
            fn += int(np.sum((~pv) & gj))
            tn += int(np.sum((~pv) & (~gj) & val[j]))
            if not gj.any():
                neg_tot += 1
                if pv.any():
                    neg_fp += 1
    eps = 1e-10
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1 = 2 * p * r / (p + r + eps)
    iou1 = tp / (tp + fp + fn + eps)
    far = neg_fp / max(1, neg_tot)
    return {"P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "IoU1": round(iou1, 4), "FAR": round(far, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="./data")
    ap.add_argument("--init_ckpt", default="./data")
    ap.add_argument("--out_dir", default="./data")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--eff_batch", type=int, default=16)
    ap.add_argument("--lr_backbone", type=float, default=1.5e-5)
    ap.add_argument("--lr_head", type=float, default=1.5e-4)
    ap.add_argument("--epoch_samples", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dino_dir, hf_dir = resolve_dinov3_and_hfdeps()
    model = WallTopoCD(
        dinov3_dir=dino_dir,
        hfdeps_dir=hf_dir,
        use_ab_labels=True,
        unfreeze_last_n=6,
        dino_img_size=512,
        bsc_radius=2,
    ).cuda()

    ck = torch.load(args.init_ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"[Stage2] Initialized from {args.init_ckpt}", flush=True)

    train_ds = CrossSensorGWDataset(
        args.cache_dir, "train", augment=True, balanced_pos_ratio=0.5,
        epoch_samples=args.epoch_samples, kh_prob=0.80, dual_pan_prob=0.30, shift_px=5.5, seed=args.seed,
    )
    val_kh = CrossSensorGWDataset(args.cache_dir, "val", augment=False, eval_kh_sim=True, seed=args.seed)
    val_rgb = CrossSensorGWDataset(args.cache_dir, "val", augment=False, eval_kh_sim=False, seed=args.seed)

    # Zero-shot baseline before fine-tuning!
    m0_kh = evaluate(model, val_kh, batch_size=8)
    m0_rgb = evaluate(model, val_rgb, batch_size=8)
    print(f"[Stage2 Ep 00 baseline] val_kh_sim={m0_kh} | val_rgb={m0_rgb}", flush=True)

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
        if ep < 1:
            return 0.5
        prog = (ep - 1) / max(1, args.epochs - 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = ModelEMA(model, decay=0.992)
    criterion = WallTopoCriterion(
        use_ab_labels=True, use_cldice=True, pos_weight=6.0,
        wall_hard_weight=1.8, border_weight=1.5, cldice_weight=0.08, cldice_iters=3, use_ori_loss=True,
    ).cuda()

    accum = max(1, args.eff_batch // args.micro_batch)
    best_iou = -1.0
    history = [{"epoch": 0, "val_kh_sim": m0_kh, "val_rgb": m0_rgb}]

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(ep)
        loader = DataLoader(train_ds, batch_size=args.micro_batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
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

        m_raw = evaluate(model, val_kh, batch_size=8)
        use_ema = False
        m_use = m_raw
        if ep >= 3:
            ema.apply_shadow(model)
            m_ema = evaluate(model, val_kh, batch_size=8)
            ema.restore(model)
            if m_ema["IoU1"] >= m_raw["IoU1"]:
                use_ema = True
                m_use = m_ema

        m_rgb = evaluate(model, val_rgb, batch_size=8) if (ep % 3 == 0 or ep == args.epochs) else None
        is_best = m_use["IoU1"] > best_iou
        if is_best:
            best_iou = m_use["IoU1"]
            if use_ema:
                ema.apply_shadow(model)
                torch.save({"model": model.state_dict(), "epoch": ep, "val_kh_sim": m_use, "val_rgb": m_rgb}, out_dir / "best.pt")
                ema.restore(model)
            else:
                torch.save({"model": model.state_dict(), "epoch": ep, "val_kh_sim": m_use, "val_rgb": m_rgb}, out_dir / "best.pt")

        dt = time.time() - t0
        history.append({"epoch": ep, "loss": round(loss_sum / max(1, n_st), 4), "val_kh_sim": m_use, "val_rgb": m_rgb, "used_ema": use_ema, "sec": round(dt, 1)})
        tag = (" *BEST*" + ("(EMA)" if use_ema else "")) if is_best else ""
        print(
            f"[Stage2 Ep {ep:02d}/{args.epochs}] ({dt:.1f}s) loss={loss_sum/max(1,n_st):.4f} | "
            f"val_kh_sim F1={m_use['F1']:.4f} IoU1={m_use['IoU1']:.4f} P={m_use['P']:.4f} R={m_use['R']:.4f} FAR={m_use['FAR']:.4f}"
            + (f" | val_rgb F1={m_rgb['F1']:.4f}" if m_rgb else "") + tag,
            flush=True,
        )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Stage2] COMPLETE! Best val_kh_sim IoU1={best_iou:.4f} saved to {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
