"""Unified 4-family Change Detection Evaluator for BOTH Great Wall 3633 and WRCD.

Exact same formulas, structuring elements, and strict list matching as `evaluate_change_3633.py`:
- `--gt_mode gw3633`:    0 = bg, 127/128 = change fg, 255 = ignore/NoData (excluded from all 4 families)
- `--gt_mode binary255`: 0 = bg, 255 = change fg (no ignore pixels; e.g., WRCD)
"""
import argparse
import csv
import glob
import os
from datetime import datetime

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
from tqdm import tqdm

IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")


def parse_args():
    parser = argparse.ArgumentParser(description="Unified 4-family CD evaluator (GW3633 & WRCD).")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--gt_dir", type=str, default=None)
    parser.add_argument("--list_file", type=str, default=None)
    parser.add_argument("--gt_mode", type=str, choices=("gw3633", "binary255"), required=True)
    parser.add_argument("--pred_dir", type=str, required=True)
    parser.add_argument("--methods", nargs="*", default=[])
    parser.add_argument("--method_name", type=str, default=None)
    parser.add_argument("--pred_threshold", type=int, default=127)
    parser.add_argument("--buffer", type=int, default=4)
    parser.add_argument("--relax", type=int, default=4)
    parser.add_argument("--expected_count", type=int, default=None)
    parser.add_argument("--allow_extra_preds", action="store_true")
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.dataset_root:
        if args.gt_dir is None:
            args.gt_dir = os.path.join(args.dataset_root, "label")
        if args.list_file is None:
            default_list = "val.txt" if args.gt_mode == "gw3633" else "test.txt"
            args.list_file = os.path.join(args.dataset_root, "list", default_list)

    if not args.gt_dir or not os.path.isdir(args.gt_dir):
        parser.error("--gt_dir must exist.")
    if not args.list_file or not os.path.isfile(args.list_file):
        parser.error("--list_file must exist.")
    return args


def normalize_key(path_or_name, strip_mask=False):
    key = os.path.splitext(os.path.basename(path_or_name))[0]
    if key.startswith("pred_"):
        key = key[5:]
    if key.endswith("_pred"):
        key = key[:-5]
    if strip_mask:
        key = key.replace("_mask", "")
    return key


def collect_image_files(folder):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(set(files))


def load_list_entries(list_file, expected_count=None):
    with open(list_file, "r", encoding="utf-8-sig") as f:
        entries = [line.strip() for line in f if line.strip()]
    if len(entries) != len(set(entries)):
        raise ValueError(f"Duplicate entries in {list_file}")
    if expected_count is not None and len(entries) != expected_count:
        raise ValueError(f"Expected {expected_count} entries in {list_file}, got {len(entries)}")
    return entries


def build_strict_pairs(gt_dir, pred_dir, list_entries, allow_extra_preds=False):
    gt_items = []
    missing_gt = []
    for name in list_entries:
        gp = os.path.join(gt_dir, name)
        if not os.path.isfile(gp):
            missing_gt.append(name)
        else:
            gt_items.append((name, gp))
    if missing_gt:
        raise FileNotFoundError(f"{len(missing_gt)} listed GT missing, e.g. {missing_gt[:5]}")

    pred_files = collect_image_files(pred_dir)
    if not pred_files:
        raise FileNotFoundError(f"No prediction images in {pred_dir}")

    def match_with(strip_mask):
        pmap = {}
        for p in pred_files:
            k = normalize_key(p, strip_mask=strip_mask)
            if k in pmap:
                raise ValueError(f"Duplicate key {k} in {pred_dir}")
            pmap[k] = p
        pairs, missing, used = [], [], set()
        for name, gp in gt_items:
            k = normalize_key(name, strip_mask=strip_mask)
            if k in pmap:
                pairs.append((name, gp, pmap[k]))
                used.add(k)
            else:
                missing.append(name)
        extra = sorted(set(pmap.keys()) - used)
        return pairs, missing, extra

    pairs, missing, extra = match_with(False)
    if missing:
        ps, ms, es = match_with(True)
        if len(ms) < len(missing):
            pairs, missing, extra = ps, ms, es
    if missing:
        raise ValueError(f"Missing {len(missing)}/{len(list_entries)} preds in {pred_dir}: {missing[:5]}")
    if extra and not allow_extra_preds:
        raise ValueError(f"Extra {len(extra)} preds in {pred_dir}: {extra[:5]}")
    return pairs


def compute_metrics_for_dir(args, pred_dir, method_name, list_entries):
    pairs = build_strict_pairs(args.gt_dir, pred_dir, list_entries, args.allow_extra_preds)
    print(f"\n=== {method_name} ({args.gt_mode}) ===")
    print(f"Pred Dir: {pred_dir} | Verified {len(pairs)}/{len(list_entries)} pairs.")

    allowed_gt = {0, 127, 128, 255} if args.gt_mode == "gw3633" else {0, 255}

    pixel_tp = pixel_fp = pixel_fn = pixel_tn = 0
    image_ious, pos_image_ious = [], []
    neg_tiles_total = neg_tiles_fp = 0
    cl_match_ref_len = cl_match_pred_len = cl_ref_len = cl_pred_len = 0
    topo_ncc = topo_lmax = topo_lref = 0
    relax_tp_prec = relax_tp_recall = relax_pred_sum = relax_gt_sum = 0

    cl_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * args.buffer + 1, 2 * args.buffer + 1))
    relax_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * args.relax + 1, 2 * args.relax + 1))

    observed_gt = set()
    pred_nz_max = 0
    pred_above = False

    it = pairs if args.quiet else tqdm(pairs, desc=method_name)
    for _, gp, pp in it:
        gt_img = np.array(Image.open(gp).convert("L"))
        pred_img = np.array(Image.open(pp).convert("L"))
        if pred_img.shape != gt_img.shape:
            raise ValueError(f"Shape mismatch: {gt_img.shape} vs {pred_img.shape}")

        gt_u = set(np.unique(gt_img).tolist())
        if gt_u - allowed_gt:
            raise ValueError(f"Unexpected GT values {sorted(gt_u - allowed_gt)} for mode={args.gt_mode} in {gp}")
        observed_gt.update(gt_u)

        pmax = int(pred_img.max())
        if pmax > 0:
            pred_nz_max = max(pred_nz_max, pmax)
            if pmax > args.pred_threshold:
                pred_above = True

        if args.gt_mode == "gw3633":
            valid_mask = gt_img != 255
            gt_bin = ((gt_img > 0) & valid_mask).astype(np.uint8)
        else:
            valid_mask = np.ones_like(gt_img, dtype=bool)
            gt_bin = (gt_img > 127).astype(np.uint8)
        pred_bin = ((pred_img > args.pred_threshold) & valid_mask).astype(np.uint8)

        gt_has = bool(gt_bin.any())
        pred_has = bool(pred_bin.any())

        tp = int(np.sum((gt_bin == 1) & (pred_bin == 1)))
        fp = int(np.sum((gt_bin == 0) & (pred_bin == 1) & valid_mask))
        fn = int(np.sum((gt_bin == 1) & (pred_bin == 0)))
        tn = int(np.sum((gt_bin == 0) & (pred_bin == 0) & valid_mask))
        pixel_tp += tp; pixel_fp += fp; pixel_fn += fn; pixel_tn += tn

        u = tp + fp + fn
        image_ious.append(1.0 if u == 0 else tp / u)
        if gt_has:
            pos_image_ious.append(tp / u if u > 0 else 0.0)
        else:
            neg_tiles_total += 1
            if pred_has:
                neg_tiles_fp += 1

        gt_skel = skeletonize(gt_bin > 0).astype(np.uint8) if gt_has else gt_bin
        pred_skel = skeletonize(pred_bin > 0).astype(np.uint8) if pred_has else pred_bin
        gt_buf = cv2.dilate(gt_bin, cl_kernel, iterations=1) if gt_has else gt_bin
        pred_buf = cv2.dilate(pred_bin, cl_kernel, iterations=1) if pred_has else pred_bin

        gs = int(gt_skel.sum()) if gt_has else 0
        ps = int(pred_skel.sum()) if pred_has else 0
        cl_ref_len += gs
        cl_pred_len += ps
        if gt_has and pred_has:
            cl_match_ref_len += int(np.sum((pred_buf > 0) & (gt_skel > 0)))
            cl_match_pred_len += int(np.sum((gt_buf > 0) & (pred_skel > 0)))

        if ps > 0:
            _, _, stats, _ = cv2.connectedComponentsWithStats(pred_skel, connectivity=8)
            lens = stats[1:, cv2.CC_STAT_AREA]
            if len(lens) > 0:
                topo_ncc += len(lens)
                lm = int(lens.max())
                if lm > topo_lmax:
                    topo_lmax = lm
        topo_lref += gs

        g_sum = int(gt_bin.sum()) if gt_has else 0
        p_sum = int(pred_bin.sum()) if pred_has else 0
        if gt_has and pred_has:
            d_gt = cv2.dilate(gt_bin, relax_kernel, iterations=1)
            d_pr = cv2.dilate(pred_bin, relax_kernel, iterations=1)
            relax_tp_prec += int(np.sum((pred_bin > 0) & (d_gt > 0)))
            relax_tp_recall += int(np.sum((gt_bin > 0) & (d_pr > 0)))
        relax_pred_sum += p_sum
        relax_gt_sum += g_sum

    if pred_nz_max > 0 and not pred_above:
        raise ValueError(f"All non-zero preds <= {args.pred_threshold} (max={pred_nz_max}) in {pred_dir}")

    eps = 1e-10
    prec = pixel_tp / (pixel_tp + pixel_fp + eps)
    rec = pixel_tp / (pixel_tp + pixel_fn + eps)
    f1 = 2.0 * prec * rec / (prec + rec + eps)
    iou1 = pixel_tp / (pixel_tp + pixel_fp + pixel_fn + eps)
    iou0 = pixel_tn / (pixel_tn + pixel_fp + pixel_fn + eps)
    miou = 0.5 * (iou1 + iou0)
    img_iou = float(np.mean(image_ious)) if image_ious else 0.0
    pos_iou = float(np.mean(pos_image_ious)) if pos_image_ious else 0.0
    neg_far = neg_tiles_fp / neg_tiles_total if neg_tiles_total > 0 else 0.0
    acc = (pixel_tp + pixel_tn) / (pixel_tp + pixel_fp + pixel_fn + pixel_tn + eps)

    cl_comp = cl_match_ref_len / (cl_ref_len + eps)
    cl_corr = cl_match_pred_len / (cl_pred_len + eps)
    cl_f1 = 2.0 * cl_comp * cl_corr / (cl_comp + cl_corr + eps)
    # Standard symmetric Wiedemann centerline quality (Eq. 28: Comp*Corr / (Comp + Corr - Comp*Corr))
    cl_iou = (cl_comp * cl_corr) / (cl_comp + cl_corr - cl_comp * cl_corr + eps)

    fi = topo_ncc / (topo_lref + eps)

    r_pre = relax_tp_prec / (relax_pred_sum + eps)
    r_rec = relax_tp_recall / (relax_gt_sum + eps)
    r_f1 = 2.0 * r_pre * r_rec / (r_pre + r_rec + eps)
    r_iou = (r_pre * r_rec) / (r_pre + r_rec - r_pre * r_rec + eps)

    row = {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Method": method_name,
        "GT_Mode": args.gt_mode,
        "GT_Dir": args.gt_dir,
        "List_File": args.list_file,
        "Pred_Dir": pred_dir,
        "Pairs": len(pairs),
        "Buffer": args.buffer,
        "Relax": args.relax,
        "Pred_Threshold": args.pred_threshold,
        "Acc": acc, "mIoU": miou, "IoU0": iou0, "IoU1": iou1,
        "Mean_IoU1_Image": img_iou, "F1": f1, "Precision": prec, "Recall": rec,
        "CL_Comp": cl_comp, "CL_Corr": cl_corr, "CL_F1": cl_f1, "CL_IoU": cl_iou,
        "Ncc": topo_ncc, "Lmax": topo_lmax, "FI": fi,
        "Relax_Pre": r_pre, "Relax_Rec": r_rec, "Relax_F1": r_f1, "Relax_IoU": r_iou,
        "Pos_Mean_IoU1": pos_iou, "Neg_Tile_FAR": neg_far,
    }
    cols = [
        "Method", "Acc", "mIoU", "IoU0", "IoU1", "Mean_IoU1_Image", "F1", "Precision", "Recall",
        "CL_Comp", "CL_Corr", "CL_F1", "CL_IoU", "Ncc", "Lmax", "FI",
        "Relax_Pre", "Relax_Rec", "Relax_F1", "Relax_IoU", "Pos_Mean_IoU1", "Neg_Tile_FAR",
    ]
    fmt = lambda k, v: f"{v:.6f}" if k == "FI" else (f"{v:.4f}" if isinstance(v, float) else str(v))
    print(f"Observed GT values: {sorted(observed_gt)}")
    print("\t".join(cols))
    print("\t".join(fmt(c, row[c]) for c in cols))
    return row


def write_results(output_file, results):
    if not results or not output_file:
        return
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    fields = [
        "Time", "Method", "GT_Mode", "GT_Dir", "List_File", "Pred_Dir", "Pairs",
        "Buffer", "Relax", "Pred_Threshold",
        "Acc", "mIoU", "IoU0", "IoU1", "Mean_IoU1_Image", "F1", "Precision", "Recall",
        "CL_Comp", "CL_Corr", "CL_F1", "CL_IoU", "Ncc", "Lmax", "FI",
        "Relax_Pre", "Relax_Rec", "Relax_F1", "Relax_IoU", "Pos_Mean_IoU1", "Neg_Tile_FAR",
    ]
    rows_by_key, order = {}, []
    if os.path.exists(output_file):
        with open(output_file, "r", newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k = r.get("Method", "")
                if k not in rows_by_key:
                    order.append(k)
                rows_by_key[k] = {c: r.get(c, "") for c in fields}
    for res in results:
        k = res["Method"]
        r = {}
        for c in fields:
            v = res[c]
            r[c] = f"{v:.6f}" if c == "FI" else (f"{v:.4f}" if isinstance(v, float) else v)
        if k not in rows_by_key:
            order.append(k)
        rows_by_key[k] = r
    with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in order:
            w.writerow(rows_by_key[k])
    print(f"Saved results to: {output_file}")


def main():
    args = parse_args()
    entries = load_list_entries(args.list_file, args.expected_count)
    runs = (
        [(m, os.path.join(args.pred_dir, m)) for m in args.methods]
        if args.methods
        else [(args.method_name or os.path.basename(os.path.normpath(args.pred_dir)), args.pred_dir)]
    )
    results = [compute_metrics_for_dir(args, pdir, m, entries) for m, pdir in runs]
    write_results(args.output_file, results)


if __name__ == "__main__":
    main()
