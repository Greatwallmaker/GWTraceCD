"""Zero-Download Verification & Quick-Look Sample Renderer for WallTopoCD.

Verifies:
  1. Core package imports (`WallTopoCD`, `WallTopoCriterion`, `eval_metrics`).
  2. End-to-end forward + Topology-Aware Loss (TAL) computation for BOTH full WallTopoCD
     (with single-date wall/orientation priors) and the BCD-only variant using a lightweight
     dummy semantic stub (`backbone_type="dummy"`, zero weight download required).
  3. Unified 4-family Wiedemann centerline evaluator (`walltopocd.utils.eval_metrics`)
     sanity check on the bundled anonymized sample tiles.
  4. Renders 4-panel quick-look previews (T1, T2, Single-Date Wall Masks, GT Change Overlay)
     for all bundled anonymized GW3633 sample tiles in `sample_data/` -> `outputs/previews/`.

Usage:
  python tools/verify_sample.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from walltopocd.models import WallTopoCD, WallTopoCriterion  # noqa: E402
from walltopocd.utils.eval_metrics import compute_metrics_for_dir  # noqa: E402


def verify_model_and_loss():
    print("[1/3] Verifying WallTopoCD architecture & TAL loss forward pass ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_a = torch.rand(1, 3, 512, 512, device=device)
    img_b = torch.rand(1, 3, 512, 512, device=device)
    gt_c = (torch.rand(1, 1, 512, 512, device=device) > 0.98).float()
    gt_a = (torch.rand(1, 1, 512, 512, device=device) > 0.95).float()
    gt_b = (torch.rand(1, 1, 512, 512, device=device) > 0.95).float()
    valid = torch.ones(1, 1, 512, 512, device=device)

    for use_ab in (True, False):
        net = WallTopoCD(
            dinov3_dir=None,
            backbone_type="dummy",
            use_ab_labels=use_ab,
            unfreeze_last_n=0,
        ).to(device).eval()
        crit = WallTopoCriterion(use_ab_labels=use_ab, use_cldice=True).to(device)
        n_dec = sum(p.numel() for n, p in net.named_parameters() if not n.startswith("backbone.")) / 1e6

        with torch.no_grad():
            out = net(img_a, img_b)
            batch = {
                "label": gt_c, "valid": valid,
                "label_A": gt_a if use_ab else None, "valid_A": valid if use_ab else None,
                "label_B": gt_b if use_ab else None, "valid_B": valid if use_ab else None,
            }
            loss_ret = crit(out, batch, epoch=5)
            loss_val = loss_ret[0].item() if isinstance(loss_ret, tuple) else loss_ret.item()

        assert out["logit_chg"].shape == (1, 1, 512, 512)
        assert out["logit_chg_128"].shape == (1, 1, 128, 128)
        if use_ab:
            assert out["wall_logit_A"].shape == (1, 1, 512, 512)
            assert out["wall_logit_B"].shape == (1, 1, 512, 512)
            assert out["logit_dis"].shape == (1, 1, 512, 512)
            assert out["logit_app"].shape == (1, 1, 512, 512)
            assert out["ori_A"].shape == (1, 2, 128, 128)
        tag = "Full (Single-Date Priors)" if use_ab else "BCD-only"
        print(
            f"  PASS {tag:26s} | Decoder/Detail Params={n_dec:.2f} M | "
            f"logit_chg={tuple(out['logit_chg'].shape)} | TAL loss={loss_val:.4f}"
        )


def verify_evaluator():
    print("[2/3] Verifying unified 4-family evaluator (Pixel, Wiedemann CL_F1/CL_IoU, Topo, UT-FAR) ...")
    sample_root = REPO_ROOT / "sample_data"
    dirs = sorted([d for d in sample_root.iterdir() if d.is_dir() and (d / "label.png").exists()])
    assert dirs, f"No sample directories found in {sample_root}"

    with tempfile.TemporaryDirectory() as tmp:
        gt_dir = Path(tmp) / "gt"
        pred_dir = Path(tmp) / "pred"
        gt_dir.mkdir()
        pred_dir.mkdir()
        names = []
        for sdir in dirs:
            fn = f"{sdir.name}.png"
            lbl = np.asarray(Image.open(sdir / "label.png").convert("L"))
            Image.fromarray(lbl).save(gt_dir / fn)
            # Oracle binary prediction (0/255) matching label==127
            pred = (((lbl > 0) & (lbl < 255)).astype(np.uint8) * 255)
            Image.fromarray(pred).save(pred_dir / fn)
            names.append(fn)

        args = SimpleNamespace(
            gt_dir=str(gt_dir),
            list_file="sample_data",
            gt_mode="gw3633",
            pred_threshold=127,
            buffer=4,
            relax=4,
            allow_extra_preds=False,
            quiet=True,
        )
        m = compute_metrics_for_dir(args, str(pred_dir), "OracleSelfCheck", names)
        assert abs(m["F1"] - 1.0) < 1e-6, f"Expected oracle F1=1.0, got {m['F1']}"
        assert abs(m["CL_IoU"] - 1.0) < 1e-6, f"Expected oracle CL_IoU=1.0, got {m['CL_IoU']}"
        assert abs(m["Neg_Tile_FAR"]) < 1e-6, f"Expected oracle UT-FAR=0.0, got {m['Neg_Tile_FAR']}"
        print(
            f"  PASS Unified Evaluator | F1={m['F1']:.4f} | CL_F1={m['CL_F1']:.4f} | "
            f"CL_IoU={m['CL_IoU']:.4f} | Relax-F1={m['Relax_F1']:.4f} | "
            f"N_cc={m['Ncc']} | L_max={m['Lmax']} | UT-FAR={m['Neg_Tile_FAR']:.4f}"
        )


def render_sample_previews():
    print("[3/3] Rendering quick-look previews for bundled anonymized sample_data/ ...")
    sample_root = REPO_ROOT / "sample_data"
    out_dir = REPO_ROOT / "outputs" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = sorted([d for d in sample_root.iterdir() if d.is_dir() and (d / "meta.json").exists()])
    assert dirs, f"No sample directories found in {sample_root}"

    for sdir in dirs:
        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        im1 = np.asarray(Image.open(sdir / "T1.png").convert("RGB"))
        im2 = np.asarray(Image.open(sdir / "T2.png").convert("RGB"))
        lbl = np.asarray(Image.open(sdir / "label.png").convert("L"))
        la = np.asarray(Image.open(sdir / "label_A.png").convert("L"))
        lb = np.asarray(Image.open(sdir / "label_B.png").convert("L"))

        # Single-date wall composite: Cyan=T1 wall only, Orange=T2 wall only, White=both intact
        wa = (la > 0) & (la < 255)
        wb = (lb > 0) & (lb < 255)
        wall_vis = (0.35 * im2.astype(np.float32)).astype(np.uint8)
        wall_vis[wa & ~wb] = [0, 210, 240]
        wall_vis[~wa & wb] = [255, 145, 20]
        wall_vis[wa & wb] = [245, 245, 245]

        # Change overlay on T2
        chg = (lbl > 0) & (lbl < 255)
        overlay = im2.copy()
        if chg.any():
            overlay[chg] = [235, 55, 55]

        fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.6), dpi=160)
        titles = [
            f"T1 (Earlier)\n{meta['category']}",
            "T2 (Later)\nGSD ~0.26 m/px",
            "Single-Date Wall Masks\n(White: intact, Cyan: T1, Orange: T2)",
            f"GT Change Mask\n(Changed px: {meta['change_pct']:.2f}%)",
        ]
        for ax, img, ttl in zip(axes, [im1, im2, wall_vis, overlay], titles):
            ax.imshow(img)
            ax.set_title(ttl, fontsize=9.0)
            ax.axis("off")
        fig.tight_layout()
        save_p = out_dir / f"{sdir.name}_preview.png"
        fig.savefig(save_p, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {save_p.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    verify_model_and_loss()
    verify_evaluator()
    render_sample_previews()
    print("\nAll WallTopoCD verification checks passed.")
