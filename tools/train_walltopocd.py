"""Unified Trainer & Evaluator for WallTopoCD v2 (Clean Architecture + Isolated Ablations).

Supports BOTH datasets under locked official protocols:
  - Great Wall 3,633 (`--gt_mode gw3633`, expected_count=727)
  - WRCD Public Road CD (`--gt_mode binary255`, expected_count=980)
"""
import argparse
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from walltopocd.models import WallTopoCD, WallTopoCriterion


def resolve_dinov3_and_hfdeps(backbone_type: str = "dinov3_sat", backbone_dir: str = None):
    env_map = {
        "dinov3_sat": "WALLTOPOCD_DINOV3_SAT_DIR",
        "dinov3_lvd": "WALLTOPOCD_DINOV3_LVD_DIR",
        "sam3": "WALLTOPOCD_SAM3_PATH",
    }
    hf_dir = os.environ.get("WALLTOPOCD_HFDEPS_DIR") or None
    bb_dir = backbone_dir or os.environ.get(env_map.get(backbone_type, ""), "") or os.environ.get("WALLTOPOCD_DINOV3_DIR", "")
    if backbone_type == "dummy":
        return None, None
    if not bb_dir or not os.path.exists(bb_dir):
        raise FileNotFoundError(
            f"Pretrained weights for '{backbone_type}' not found. "
            f"Pass --backbone_dir or set {env_map.get(backbone_type, 'WALLTOPOCD_DINOV3_DIR')}."
        )
    return bb_dir, hf_dir


def resolve_eval_python():
    return sys.executable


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


def _shift_img_and_mask(img: np.ndarray, mask: np.ndarray, dx: float, dy: float):
    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    h, w = img.shape[:2]
    img_s = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    m_s = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) if mask is not None else None
    return img_s, m_s


class WallTopoDataset(Dataset):
    def __init__(
        self,
        cache_dir: str,
        split: str,
        use_ab_labels: bool = True,
        augment: bool = False,
        balanced_pos_ratio: float = 0.5,
        epoch_samples: int = 0,
        micro_shift_px: float = 2.0,
        seed: int = 42,
    ):
        self.cache_dir = Path(cache_dir)
        self.rows = json.loads((self.cache_dir / "manifest.json").read_text("utf-8"))
        self.split = split
        self.use_ab_labels = use_ab_labels
        self.augment = augment
        self.balanced_pos_ratio = balanced_pos_ratio
        self.micro_shift_px = micro_shift_px
        self.seed = seed
        self.epoch = 0

        self.A = np.load(self.cache_dir / "A.npy", mmap_mode="r")
        self.B = np.load(self.cache_dir / "B.npy", mmap_mode="r")
        self.Y = np.load(self.cache_dir / "label.npy", mmap_mode="r")
        self.LA = np.load(self.cache_dir / "label_A.npy", mmap_mode="r") if use_ab_labels else None
        self.LB = np.load(self.cache_dir / "label_B.npy", mmap_mode="r") if use_ab_labels else None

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
        la = np.array(self.LA[i], copy=True) if self.use_ab_labels else None
        lb = np.array(self.LB[i], copy=True) if self.use_ab_labels else None

        if self.augment:
            rng = np.random.default_rng(self.seed + self.epoch * 100000 + j * 31 + i)
            k = int(rng.integers(4))
            flip = bool(rng.integers(2))
            if k:
                a = np.rot90(a, k)
                b = np.rot90(b, k)
                y = np.rot90(y, k)
                if la is not None:
                    la = np.rot90(la, k)
                    lb = np.rot90(lb, k)
            if flip:
                a = a[:, ::-1]
                b = b[:, ::-1]
                y = y[:, ::-1]
                if la is not None:
                    la = la[:, ::-1]
                    lb = lb[:, ::-1]

            if rng.random() < 0.35:
                s = int(rng.integers(432, 504))
                y0 = int(rng.integers(0, 512 - s + 1))
                x0 = int(rng.integers(0, 512 - s + 1))
                a = cv2.resize(a[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
                b = cv2.resize(b[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
                y = cv2.resize(y[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
                if la is not None:
                    la = cv2.resize(la[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
                    lb = cv2.resize(lb[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)

            if rng.random() < 0.60:
                if rng.random() < 0.5:
                    a = _photometric_jitter(a, rng)
                else:
                    b = _photometric_jitter(b, rng)

            if self.micro_shift_px > 0 and not (y == 1).any() and rng.random() < 0.50:
                dx = float(rng.uniform(-self.micro_shift_px, self.micro_shift_px))
                dy = float(rng.uniform(-self.micro_shift_px, self.micro_shift_px))
                b, lb = _shift_img_and_mask(b, lb, dx, dy)

        item = {
            "a": torch.from_numpy(a.transpose(2, 0, 1).copy()).float().div_(255.0),
            "b": torch.from_numpy(b.transpose(2, 0, 1).copy()).float().div_(255.0),
            "label": torch.from_numpy((y == 1).astype(np.float32))[None],
            "valid": torch.from_numpy((y != 255).astype(np.float32))[None],
            "idx": i,
        }
        if self.use_ab_labels:
            item["label_A"] = torch.from_numpy((la == 1).astype(np.float32))[None]
            item["valid_A"] = torch.from_numpy((la != 255).astype(np.float32))[None]
            item["label_B"] = torch.from_numpy((lb == 1).astype(np.float32))[None]
            item["valid_B"] = torch.from_numpy((lb != 255).astype(np.float32))[None]
        return item


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.994):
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
def evaluate_split(model, dataset: WallTopoDataset, batch_size: int, tta: bool = False, export_dir: str = None, thr: float = 0.5):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    if export_dir:
        Path(export_dir).mkdir(parents=True, exist_ok=True)

    tp = fp = fn = tn = 0
    neg_total = neg_fp = 0
    for batch in loader:
        a = batch["a"].cuda(non_blocking=True)
        b = batch["b"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if not tta:
                prob = torch.sigmoid(model(a, b)["logit_chg"].float())
            else:
                p0 = torch.sigmoid(model(a, b)["logit_chg"].float())
                p1 = torch.flip(torch.sigmoid(model(torch.flip(a, [3]), torch.flip(b, [3]))["logit_chg"].float()), [3])
                p2 = torch.flip(torch.sigmoid(model(torch.flip(a, [2]), torch.flip(b, [2]))["logit_chg"].float()), [2])
                p3 = torch.flip(torch.sigmoid(model(torch.flip(a, [2, 3]), torch.flip(b, [2, 3]))["logit_chg"].float()), [2, 3])
                prob = 0.25 * (p0 + p1 + p2 + p3)

        pred = (prob[:, 0] >= thr).cpu().numpy()
        gt_np = (batch["label"][:, 0].numpy() > 0.5)
        val_np = (batch["valid"][:, 0].numpy() > 0.5)
        idxs = batch["idx"].tolist()

        for j, idx in enumerate(idxs):
            pj = pred[j]
            gj = gt_np[j]
            vj = val_np[j]
            pv = pj & vj
            tp += int(np.sum(pv & gj))
            fp += int(np.sum(pv & (~gj) & vj))
            fn += int(np.sum((~pv) & gj))
            tn += int(np.sum((~pv) & (~gj) & vj))
            if not gj.any():
                neg_total += 1
                if pv.any():
                    neg_fp += 1
            if export_dir:
                fn_name = dataset.rows[idx]["filename"]
                Image.fromarray(pj.astype(np.uint8) * 255).save(Path(export_dir) / fn_name)

    eps = 1e-10
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    iou1 = tp / (tp + fp + fn + eps)
    iou0 = tn / (tn + fp + fn + eps)
    miou = 0.5 * (iou1 + iou0)
    far = neg_fp / max(1, neg_total)
    return {
        "Precision": prec, "Recall": rec, "F1": f1, "IoU1": iou1, "mIoU": miou,
        "Neg_Tile_FAR": far, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def save_ckpt(path: Path, state: dict):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_ckpt(path: Path, map_location="cuda"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default=None, help="Optional workspace root containing data/ and cache/ subfolders.")
    ap.add_argument("--cache_dir", default=None, help="Explicit cache directory (overrides <work_dir>/cache).")
    ap.add_argument("--dataset_root", default=None, help="Explicit dataset root for post-training unified eval.")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--run_name", default="walltopocd_run")
    ap.add_argument("--gt_mode", choices=("gw3633", "binary255"), required=True)
    ap.add_argument("--use_ab_labels", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--eff_batch", type=int, default=16)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--lr_backbone", type=float, default=3e-5)
    ap.add_argument("--unfreeze_last_n", type=int, default=6)
    ap.add_argument("--dino_img_size", type=int, default=512)
    ap.add_argument("--backbone_type", choices=("dinov3_sat", "dinov3_lvd", "sam3", "dummy"), default="dinov3_sat")
    ap.add_argument("--backbone_dir", default=None)
    ap.add_argument("--backbone_img_size", type=int, default=0)
    ap.add_argument("--pos_weight", type=float, default=6.0)
    ap.add_argument("--cldice_weight", type=float, default=0.08)
    ap.add_argument("--cldice_iters", type=int, default=3)
    ap.add_argument("--micro_shift_px", type=float, default=2.0)
    ap.add_argument("--balanced_pos_ratio", type=float, default=0.5)
    ap.add_argument("--epoch_samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--disable_bsc", action="store_true")
    ap.add_argument("--disable_oacp", action="store_true")
    ap.add_argument("--disable_detail512", action="store_true")
    ap.add_argument("--disable_cldice", action="store_true")
    ap.add_argument("--disable_global_tf", action="store_true")
    ap.add_argument("--disable_dad", action="store_true")
    ap.add_argument("--disable_flank_contrast", action="store_true")
    ap.add_argument("--bsc_radius", type=int, default=2)
    ap.add_argument("--disable_bsc_null", action="store_true")
    ap.add_argument("--oacp_2axis_only", action="store_true")
    ap.add_argument("--oacp_diag_only", action="store_true")
    ap.add_argument("--disable_oacp_ori_route", action="store_true")
    ap.add_argument("--disable_hard_weights", action="store_true")
    ap.add_argument("--clean_last_ckpt", action="store_true")
    ap.add_argument("--eval_tta", action="store_true")
    ap.add_argument("--skip_official_eval", action="store_true")
    ap.add_argument("--val_interval", type=int, default=1)
    ap.add_argument("--val_dense_from", type=int, default=1)
    ap.add_argument("--ema_val_from", type=int, default=6)
    args = ap.parse_args()

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    work = Path(args.work_dir) if args.work_dir else None
    cache_dir = Path(args.cache_dir) if args.cache_dir else (work / "cache" if work else None)
    if cache_dir is None:
        ap.error("Provide either --work_dir or --cache_dir.")
    data_root = Path(args.dataset_root) if args.dataset_root else (work / "data" if work else None)
    out_root = Path(args.out_dir) if args.out_dir else (work if work else cache_dir.parent / "outputs")
    run_dir = out_root / "runs" / args.run_name
    pred_dir = out_root / "preds" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    dino_dir, hf_dir = resolve_dinov3_and_hfdeps(args.backbone_type, args.backbone_dir)
    model = WallTopoCD(
        dinov3_dir=dino_dir,
        hfdeps_dir=hf_dir,
        use_ab_labels=args.use_ab_labels,
        unfreeze_last_n=args.unfreeze_last_n,
        dino_img_size=args.dino_img_size,
        backbone_type=args.backbone_type,
        backbone_img_size=args.backbone_img_size,
        disable_bsc=args.disable_bsc,
        disable_oacp=args.disable_oacp,
        disable_detail512=args.disable_detail512,
        disable_global_tf=args.disable_global_tf,
        disable_dad=args.disable_dad,
        disable_flank_contrast=args.disable_flank_contrast,
        bsc_radius=args.bsc_radius,
        disable_bsc_null=args.disable_bsc_null,
        oacp_2axis_only=args.oacp_2axis_only,
        oacp_diag_only=args.oacp_diag_only,
        disable_oacp_ori_route=args.disable_oacp_ori_route,
    ).cuda()

    n_tot = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accum = max(1, args.eff_batch // args.micro_batch)

    bb_params, head_params = [], []
    for k, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if k.startswith("backbone."):
            bb_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if bb_params:
        param_groups.append({"params": bb_params, "lr": args.lr_backbone})
    param_groups.append({"params": head_params, "lr": args.lr_head})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    def lr_lambda(ep):
        if ep < 2:
            return float(ep + 1) / 2.0
        prog = (ep - 2) / max(1, args.epochs - 2)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = ModelEMA(model, decay=0.994)

    criterion = WallTopoCriterion(
        use_ab_labels=args.use_ab_labels,
        use_cldice=(not args.disable_cldice),
        pos_weight=args.pos_weight,
        wall_hard_weight=(1.0 if args.disable_hard_weights else 1.8),
        border_weight=(1.0 if args.disable_hard_weights else 1.5),
        pos_core_weight=1.0,
        cldice_weight=args.cldice_weight,
        cldice_iters=args.cldice_iters,
        use_ori_loss=(not args.disable_oacp_ori_route) and (not args.disable_oacp),
    ).cuda()

    train_ds = WallTopoDataset(
        str(cache_dir), "train", use_ab_labels=args.use_ab_labels, augment=True,
        balanced_pos_ratio=args.balanced_pos_ratio, epoch_samples=args.epoch_samples,
        micro_shift_px=args.micro_shift_px, seed=args.seed,
    )
    val_ds = WallTopoDataset(
        str(cache_dir), "val", use_ab_labels=args.use_ab_labels, augment=False, seed=args.seed,
    )

    start_ep = 1
    best_iou1 = -1.0
    best_ep = 0
    best_metrics = None
    history = []

    last_ckpt = run_dir / "last.pt"
    if last_ckpt.exists():
        ck = load_ckpt(last_ckpt, map_location="cuda")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if "ema" in ck:
            ema.shadow = {k: v.cuda() for k, v in ck["ema"].items()}
        start_ep = ck["epoch"] + 1
        best_iou1 = ck["best_iou1"]
        best_ep = ck["best_ep"]
        best_metrics = ck["best_metrics"]
        history = ck["history"]
        print(f"[{args.run_name}] Resumed from Ep {ck['epoch']} (best_ep={best_ep}, IoU1={best_iou1:.4f})", flush=True)

    print(
        f"[{args.run_name}] v3 gt_mode={args.gt_mode} use_ab={args.use_ab_labels} "
        f"params={n_tot/1e6:.2f}M (trainable={n_train/1e6:.2f}M) "
        f"epochs={args.epochs} micro={args.micro_batch} accum={accum} eff_bs={args.micro_batch*accum} "
        f"train_ep_n={len(train_ds)} val_n={len(val_ds)}",
        flush=True,
    )

    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(ep)
        loader = DataLoader(
            train_ds, batch_size=args.micro_batch, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True, persistent_workers=False,
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        n_steps = 0
        for step, batch in enumerate(loader, 1):
            a = batch["a"].cuda(non_blocking=True)
            b = batch["b"].cuda(non_blocking=True)
            gpu_batch = {k: v.cuda(non_blocking=True) for k, v in batch.items() if k not in ("a", "b", "idx")}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(a, b)
            loss, _ = criterion(out, gpu_batch, epoch=ep)
            (loss / accum).backward()
            loss_acc += float(loss.detach())
            n_steps += 1
            if step % accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(bb_params + head_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)

        sched.step()

        do_val = (ep >= args.val_dense_from) or (ep % max(1, args.val_interval) == 0) or (ep == args.epochs)
        if not do_val:
            dt = time.time() - t0
            history.append({"epoch": ep, "loss": loss_acc / max(1, n_steps), "val": None, "used_ema": False, "sec": round(dt, 1)})
            print(
                f"[{args.run_name}] Ep {ep:02d}/{args.epochs} ({dt:.1f}s) loss={loss_acc/max(1,n_steps):.4f} | val skipped",
                flush=True,
            )
            continue

        m_raw = evaluate_split(model, val_ds, batch_size=max(4, args.micro_batch), tta=False)
        use_ema = False
        m_use = m_raw
        if ep >= args.ema_val_from:
            ema.apply_shadow(model)
            m_ema = evaluate_split(model, val_ds, batch_size=max(4, args.micro_batch), tta=False)
            ema.restore(model)
            if m_ema["IoU1"] >= m_raw["IoU1"]:
                use_ema = True
                m_use = m_ema

        dt = time.time() - t0
        is_best = m_use["IoU1"] > best_iou1
        if is_best:
            best_iou1 = m_use["IoU1"]
            best_ep = ep
            best_metrics = dict(m_use, used_ema=use_ema)
            if use_ema:
                ema.apply_shadow(model)
                save_ckpt(run_dir / "best.pt", {"model": model.state_dict(), "epoch": ep, "metrics": best_metrics})
                ema.restore(model)
            else:
                save_ckpt(run_dir / "best.pt", {"model": model.state_dict(), "epoch": ep, "metrics": best_metrics})

        history.append({"epoch": ep, "loss": loss_acc / max(1, n_steps), "val": m_use, "used_ema": use_ema, "sec": round(dt, 1)})
        save_ckpt(last_ckpt, {
            "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "ema": {k: v.cpu() for k, v in ema.shadow.items()},
            "best_iou1": best_iou1, "best_ep": best_ep, "best_metrics": best_metrics, "history": history,
        })
        tag = (" *BEST*" + ("(EMA)" if use_ema else "")) if is_best else ""
        print(
            f"[{args.run_name}] Ep {ep:02d}/{args.epochs} ({dt:.1f}s) loss={loss_acc/max(1,n_steps):.4f} | "
            f"val F1={m_use['F1']:.4f} (P={m_use['Precision']:.4f} R={m_use['Recall']:.4f}) "
            f"IoU1={m_use['IoU1']:.4f} FAR={m_use['Neg_Tile_FAR']:.4f}{tag}",
            flush=True,
        )

    best_ck = load_ckpt(run_dir / "best.pt", map_location="cuda")
    model.load_state_dict(best_ck["model"])
    final_raw = evaluate_split(model, val_ds, batch_size=max(4, args.micro_batch), tta=False, export_dir=str(pred_dir))
    final_tta = None
    if args.eval_tta:
        tta_dir = out_root / "preds" / f"{args.run_name}_tta"
        final_tta = evaluate_split(model, val_ds, batch_size=max(4, args.micro_batch), tta=True, export_dir=str(tta_dir))
        print(
            f"[{args.run_name}_tta] TTA F1={final_tta['F1']:.4f} (P={final_tta['Precision']:.4f} R={final_tta['Recall']:.4f}) "
            f"IoU1={final_tta['IoU1']:.4f} FAR={final_tta['Neg_Tile_FAR']:.4f}",
            flush=True,
        )

    elapsed = time.time() - t_start
    res = {
        "status": "complete",
        "version": "v3",
        "run_name": args.run_name,
        "gt_mode": args.gt_mode,
        "use_ab_labels": args.use_ab_labels,
        "dino_img_size": args.dino_img_size,
        "backbone_type": args.backbone_type,
        "backbone_dir": dino_dir,
        "ablation_flags": {
            "disable_detail512": args.disable_detail512,
            "disable_flank_contrast": args.disable_flank_contrast,
            "disable_global_tf": args.disable_global_tf,
            "disable_bsc": args.disable_bsc,
            "bsc_radius": args.bsc_radius,
            "disable_bsc_null": args.disable_bsc_null,
            "disable_oacp": args.disable_oacp,
            "disable_dad": args.disable_dad,
            "oacp_2axis_only": args.oacp_2axis_only,
            "oacp_diag_only": args.oacp_diag_only,
            "disable_oacp_ori_route": args.disable_oacp_ori_route,
            "disable_cldice": args.disable_cldice,
            "disable_hard_weights": args.disable_hard_weights,
            "cldice_weight": args.cldice_weight,
            "cldice_iters": args.cldice_iters,
        },
        "params_total": n_tot,
        "params_trainable": n_train,
        "selected_epoch": best_ep,
        "val_pixel_raw": final_raw,
        "val_pixel_tta": final_tta,
        "elapsed_seconds": round(elapsed, 1),
        "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    }
    (run_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.clean_last_ckpt and last_ckpt.exists():
        last_ckpt.unlink()
    print(
        f"[{args.run_name}] COMPLETE in {elapsed/60:.1f} min (best ep {best_ep}, IoU1={final_raw['IoU1']:.4f}, F1={final_raw['F1']:.4f})",
        flush=True,
    )

    eval_py = resolve_eval_python()
    eval_script = Path(__file__).resolve().parent / "evaluate_unified.py"
    if not args.skip_official_eval and eval_py and eval_script.exists() and data_root and data_root.exists():
        exp_cnt = "727" if args.gt_mode == "gw3633" else "980"
        csv_name = "results_gw3633_v2.csv" if args.gt_mode == "gw3633" else "results_wrcd_v2.csv"
        for mname, pdir in ([(args.run_name, pred_dir)] + ([(f"{args.run_name}_tta", out_root / "preds" / f"{args.run_name}_tta")] if args.eval_tta else [])):
            cmd = [
                eval_py, str(eval_script),
                "--dataset_root", str(data_root),
                "--gt_mode", args.gt_mode,
                "--expected_count", exp_cnt,
                "--pred_dir", str(pdir),
                "--method_name", mname,
                "--output_file", str(out_root / csv_name),
                "--quiet",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(r.stdout, flush=True)


if __name__ == "__main__":
    main()
