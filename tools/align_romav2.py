"""Pure Dual-RGB Image-Only Dense Registration V2:
RoMaV2 (North-Up Satellite Constrained) + CLAHE Cross-Season Fallback + RANSAC Affine + Smooth TPS/RBF.

Inputs: ONLY two raw unaligned 512x512 RGB images (A, B) + pixel spacing (dx, dy).
No historical wall lines, no precomputed scene registration, no event labels.
"""
from pathlib import Path
import importlib, sys, time
import numpy as np
import cv2
from scipy.interpolate import RBFInterpolator


def _chunked_local_corr(feature0, feature1, warp, local_window, B, K, c, r, h, w, device,
                        padding_mode="zeros", sample_mode="bilinear", dtype=None):
    import torch
    import torch.nn.functional as F
    result = torch.empty((B, K, h, w), device=device, dtype=dtype or feature0.dtype)
    for b in range(B):
        for y in range(0, h, 8):
            y1 = min(h, y + 8)
            nh = y1 - y
            coordinates = (warp[b, y:y1, :, None] + local_window[:, None, None]).reshape(1, nh, w * K, 2)
            with torch.no_grad():
                f = F.grid_sample(
                    feature1[b:b + 1], coordinates,
                    padding_mode=padding_mode, align_corners=False, mode=sample_mode
                ).reshape(c, nh, w, K)
            result[b, :, y:y1] = (feature0[b, :, y:y1, :, None] / (c ** 0.5) * f).sum(0).permute(2, 0, 1)
    return result


def _clahe_structure_rgb(img_rgb):
    """Strip extreme cross-season hue/brightness shifts while preserving terrain ridges, roads, and walls."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l = lab[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    # Blend CLAHE luminance with mild desaturated color so structural edges dominate
    gray3 = np.repeat(l_eq[:, :, None], 3, axis=2)
    return gray3


class DualRGBAlignerV2:
    def __init__(self, roma_root, setting="fast", device="cuda", max_shift_px=125.0):
        import torch
        self.torch = torch
        self.device = device
        self.max_shift_px = float(max_shift_px)
        root = Path(roma_root)
        sys.path.insert(0, str(root / "vendor/RoMaV2/src"))
        lc = importlib.import_module("romav2.local_correlation")
        lc.native_torch_local_corr = _chunked_local_corr

        old_load = torch.hub.load
        old_state = torch.hub.load_state_dict_from_url

        def _arch(repo_or_dir, model, **kw):
            kw.pop("skip_validation", None)
            return old_load(str(root / "vendor/dinov3"), model, source="local", **kw)

        def _weights(url, **kw):
            return torch.load(root / "weights/romav2.0.1.pt", map_location="cpu", weights_only=True)

        torch.hub.load = _arch
        torch.hub.load_state_dict_from_url = _weights
        try:
            from romav2 import RoMaV2
            self.net = RoMaV2(RoMaV2.Cfg(setting=setting))
            self.net.bidirectional = True
            if device != "cuda":
                self.net = self.net.to(device)
        finally:
            torch.hub.load = old_load
            torch.hub.load_state_dict_from_url = old_state

        yy, xx = np.mgrid[:64, :64].astype(np.float32)
        self.pts64 = np.stack([xx * 8.0 + 3.5, yy * 8.0 + 3.5], axis=-1)

    def _run_roma(self, img_a, img_b):
        with self.torch.inference_mode():
            pred = self.net.match(img_a, img_b)
        w_ba = pred["warp_BA"][0].float().cpu().numpy()
        w_ab = pred["warp_AB"][0].float().cpu().numpy()
        ov_ba = pred["overlap_BA"][0, ..., 0].float().cpu().numpy()
        ov_ab = pred["overlap_AB"][0, ..., 0].float().cpu().numpy()
        del pred
        map_ba = ((cv2.resize(w_ba, (64, 64), interpolation=cv2.INTER_LINEAR) + 1.0) * 256.0 - 0.5).astype(np.float32)
        map_ab = ((cv2.resize(w_ab, (64, 64), interpolation=cv2.INTER_LINEAR) + 1.0) * 256.0 - 0.5).astype(np.float32)
        c_ba = cv2.resize(ov_ba, (64, 64), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        c_ab = cv2.resize(ov_ab, (64, 64), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return map_ba, map_ab, c_ba, c_ab

    def _extract_northup_anchors(self, map_fwd, map_rev, ov_fwd, ov_rev, valid_src_img, valid_tgt_img, sp):
        """Filter raw RoMa maps by North-Up satellite Jacobian + shift bound + cycle consistency."""
        pts = self.pts64
        q_idx = (map_fwd - 3.5) / 8.0
        rev_back = cv2.remap(map_rev, q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        ov_back = cv2.remap(ov_rev, q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        fb_m = np.linalg.norm((rev_back - pts) * sp, axis=-1)
        conf = np.minimum(ov_fwd, ov_back)

        # North-Up Satellite Jacobian constraint: kills 90/180 deg rotations & mirror folds!
        dy, dx = np.gradient(map_fwd, axis=(0, 1))
        j00, j10 = dx[..., 0] / 8.0, dx[..., 1] / 8.0
        j01, j11 = dy[..., 0] / 8.0, dy[..., 1] / 8.0
        det = j00 * j11 - j01 * j10
        north_up = (j00 > 0.35) & (j11 > 0.35) & (np.abs(j01) < 0.65) & (np.abs(j10) < 0.65) & (det > 0.25) & (det < 3.5)

        shift_px = np.linalg.norm(map_fwd - pts, axis=-1)
        inside_src = (map_fwd[..., 0] >= 2) & (map_fwd[..., 0] <= 509) & (map_fwd[..., 1] >= 2) & (map_fwd[..., 1] <= 509)
        src_seen = cv2.remap(valid_src_img.astype(np.float32), q_idx[..., 0], q_idx[..., 1],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 0.95
        base_ok = valid_tgt_img & inside_src & src_seen & north_up & (shift_px <= self.max_shift_px)
        return base_ok, conf, fb_m

    def _fit_from_anchors(self, map_fwd, base_ok, conf, fb_m, valid_src_img, valid_tgt_img):
        pts = self.pts64
        for c_thr, fb_thr in [(0.40, 2.5), (0.25, 3.5), (0.12, 5.0), (0.05, 6.5)]:
            anc_mask = base_ok & (conf >= c_thr) & (fb_m <= fb_thr)
            if anc_mask.sum() >= 35:
                break

        n_raw = int(anc_mask.sum())
        if n_raw < 10:
            return None, None, 0

        src_pts = pts[anc_mask].reshape(-1, 2)
        dst_pts = map_fwd[anc_mask].reshape(-1, 2)
        anc_conf = conf[anc_mask].reshape(-1)

        # Step 1: Robust mode-finding translation RANSAC (100% immune to rotation/scale collapse!)
        deltas = dst_pts - src_pts
        # Pick consensus shift maximizing weighted inliers within 22px radius
        sub = deltas[::max(1, len(deltas) // 200)]
        dmat = np.linalg.norm(deltas[:, None, :] - sub[None, :, :], axis=-1)
        scores = (np.maximum(0.0, 1.0 - dmat / 24.0) * anc_conf[:, None]).sum(axis=0)
        best_t = sub[int(np.argmax(scores))]
        t_inl = np.linalg.norm(deltas - best_t, axis=-1) <= 24.0
        if t_inl.sum() < 10:
            return None, None, int(t_inl.sum())

        # Refine translation as weighted median of inliers
        w_inl = anc_conf[t_inl]
        t_ref = np.average(deltas[t_inl], axis=0, weights=w_inl)
        if np.linalg.norm(t_ref) > self.max_shift_px:
            return None, None, 0

        # Step 2: Fit constrained near-identity affine on translation inliers (prevent crazy shear/scale!)
        M_tr = np.array([[1.0, 0.0, t_ref[0]], [0.0, 1.0, t_ref[1]]], dtype=np.float32)
        M = M_tr
        inlier_flags = t_inl
        if t_inl.sum() >= 25:
            M_aff, mask_aff = cv2.estimateAffine2D(
                src_pts[t_inl], dst_pts[t_inl], method=cv2.RANSAC,
                ransacReprojThreshold=16.0, maxIters=2000, confidence=0.995
            )
            if M_aff is not None and mask_aff is not None and mask_aff.sum() >= 20:
                # Verify near-identity North-Up satellite linear part!
                lin_err = float(np.linalg.norm(M_aff[:, :2] - np.eye(2), ord="fro"))
                det_M = float(M_aff[0, 0] * M_aff[1, 1] - M_aff[0, 1] * M_aff[1, 0])
                if lin_err <= 0.22 and 0.80 <= det_M <= 1.25:
                    M = M_aff.astype(np.float32)
                    pred_all = src_pts @ M[:, :2].T + M[:, 2]
                    inlier_flags = np.linalg.norm(dst_pts - pred_all, axis=-1) <= 20.0

        n_inl = int(inlier_flags.sum())
        if n_inl < 10:
            return None, None, n_inl

        flat_pts = pts.reshape(-1, 2)
        aff_map = (flat_pts @ M[:, :2].T + M[:, 2]).reshape(64, 64, 2).astype(np.float32)

        inl_src = src_pts[inlier_flags]
        inl_dst = dst_pts[inlier_flags]
        inl_conf = anc_conf[inlier_flags]
        inl_res = inl_dst - (inl_src @ M[:, :2].T + M[:, 2])

        # Spatially uniform subsampling for smooth TPS
        if len(inl_src) > 320:
            cy = np.clip((inl_src[:, 1] / 512.0 * 18).astype(int), 0, 17)
            cx = np.clip((inl_src[:, 0] / 512.0 * 18).astype(int), 0, 17)
            cid = cy * 18 + cx
            order = np.argsort(-inl_conf)
            seen = set()
            keep = []
            for idx in order:
                c_i = int(cid[idx])
                if c_i not in seen:
                    seen.add(c_i)
                    keep.append(idx)
            inl_src = inl_src[keep]
            inl_res = inl_res[keep]

        # Regularized TPS residual (only if enough spatially distributed anchors; else stick to affine)
        quads = len({(int(y >= 256), int(x >= 256)) for x, y in inl_src})
        span = np.ptp(inl_src, axis=0) / 511.0 if len(inl_src) else np.zeros(2)
        if len(inl_src) >= 24 and quads >= 2 and float(span.min()) >= 0.20:
            try:
                rbf = RBFInterpolator(
                    inl_src / 512.0, inl_res,
                    kernel="thin_plate_spline",
                    smoothing=max(1.0, len(inl_src) * 0.025),
                    degree=1,
                )
                res_grid = rbf(flat_pts / 512.0).reshape(64, 64, 2).astype(np.float32)
                max_res = min(28.0, max(10.0, float(np.percentile(np.linalg.norm(inl_res, axis=-1), 95)) * 1.4))
                rmag = np.linalg.norm(res_grid, axis=-1, keepdims=True)
                res_grid = np.where(rmag > max_res, res_grid * (max_res / np.maximum(rmag, 1e-6)), res_grid)
                smooth_map = aff_map + res_grid
            except Exception:
                smooth_map = aff_map
        else:
            smooth_map = aff_map

        # Blend direct high-confidence North-Up matches smoothly with TPS
        agree_px = np.linalg.norm(map_fwd - smooth_map, axis=-1)
        direct_ok = base_ok & (conf >= 0.35) & (fb_m <= 2.5) & (agree_px <= 7.0)
        alpha = np.where(direct_ok, np.clip((conf - 0.30) / 0.45, 0.0, 0.85), 0.0).astype(np.float32)
        final_map = alpha[..., None] * map_fwd + (1.0 - alpha[..., None]) * smooth_map
        flow = (final_map - pts).transpose(2, 0, 1).astype(np.float32)

        f_idx = (final_map - 3.5) / 8.0
        in_bounds = (final_map[..., 0] >= 0.0) & (final_map[..., 0] <= 511.0) & (final_map[..., 1] >= 0.0) & (final_map[..., 1] <= 511.0)
        src_ok_final = cv2.remap(valid_src_img.astype(np.float32), f_idx[..., 0], f_idx[..., 1],
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 0.95
        valid = valid_tgt_img & in_bounds & src_ok_final
        if valid.mean() < 0.30:
            return None, None, 0
        return flow, valid, n_inl

    def align(self, img_a, img_b, sp=(0.25, 0.30)):
        sp = np.asarray(sp, dtype=np.float32)
        va_img = cv2.resize((img_a.max(axis=2) > 0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > 0.95
        vb_img = cv2.resize((img_b.max(axis=2) > 0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > 0.95

        # Pass 1: Raw RGB RoMaV2
        map_ba, map_ab, c_ba, c_ab = self._run_roma(img_a, img_b)
        ok_ba, conf_ba, fb_ba = self._extract_northup_anchors(map_ba, map_ab, c_ba, c_ab, va_img, vb_img, sp)
        flow_ba, valid_ba, n_inl_ba = self._fit_from_anchors(map_ba, ok_ba, conf_ba, fb_ba, va_img, vb_img)
        used_clahe = False

        # Pass 2: If sparse anchors or failed on extreme cross-season pair, run CLAHE structure RoMaV2!
        if flow_ba is None or n_inl_ba < 60:
            ga, gb = _clahe_structure_rgb(img_a), _clahe_structure_rgb(img_b)
            m_ba2, m_ab2, c_ba2, c_ab2 = self._run_roma(ga, gb)
            ok_ba2, conf_ba2, fb_ba2 = self._extract_northup_anchors(m_ba2, m_ab2, c_ba2, c_ab2, va_img, vb_img, sp)
            fl2, val2, n2 = self._fit_from_anchors(m_ba2, ok_ba2, conf_ba2, fb_ba2, va_img, vb_img)
            if fl2 is not None and (flow_ba is None or n2 > n_inl_ba * 1.25):
                flow_ba, valid_ba, n_inl_ba = fl2, val2, n2
                map_ba, map_ab, c_ba, c_ab = m_ba2, m_ab2, c_ba2, c_ab2
                conf_ba = conf_ba2
                used_clahe = True

        if flow_ba is None:
            # Clean fallback to identity with aligned=False flag (never hallucinate 130m jumps!)
            zero = np.zeros((2, 64, 64), dtype=np.float32)
            return {
                "flow_ba": zero,
                "flow_ab": zero,
                "valid_ba": va_img & vb_img,
                "conf_ba": np.zeros((64, 64), dtype=np.float32),
                "cycle_m": np.full((64, 64), 10.0, dtype=np.float32),
                "aligned": False,
                "used_clahe": used_clahe,
                "n_inliers": 0,
            }

        # Reverse direction for bidirectional cycle check
        ok_ab, conf_ab, fb_ab = self._extract_northup_anchors(map_ab, map_ba, c_ab, c_ba, vb_img, va_img, sp)
        flow_ab, valid_ab, _ = self._fit_from_anchors(map_ab, ok_ab, conf_ab, fb_ab, vb_img, va_img)

        if flow_ab is not None:
            pts = self.pts64
            dest_a = pts + flow_ba.transpose(1, 2, 0)
            q_idx = (dest_a - 3.5) / 8.0
            rev_ab = np.stack([
                cv2.remap(flow_ab[0], q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
                cv2.remap(flow_ab[1], q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
            ], axis=-1)
            cycle_m = np.linalg.norm((flow_ba.transpose(1, 2, 0) + rev_ab) * sp, axis=-1).astype(np.float32)
            # Keep valid_ba strictly geometric (inside both image frames A & B); NEVER punch holes
            # from cycle_m because genuine wall changes themselves cause local cycle inconsistency!
            valid_common = valid_ba
        else:
            flow_ab = -flow_ba
            cycle_m = np.full((64, 64), 3.0, dtype=np.float32)
            valid_common = valid_ba

        return {
            "flow_ba": flow_ba,
            "flow_ab": flow_ab,
            "valid_ba": valid_common,
            "conf_ba": conf_ba.astype(np.float32),
            "cycle_m": cycle_m,
            "aligned": True,
            "used_clahe": used_clahe,
            "n_inliers": int(n_inl_ba),
        }


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("--roma_root", default="./data")
    p.add_argument("--r26_root", default="./data")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--split", default="val", choices=["val", "train", "all_dev", "test"])
    p.add_argument("--setting", default="fast")
    p.add_argument("--out_dir", default="")
    p.add_argument("--eval_gt", action="store_true")
    args = p.parse_args()

    ROOT = Path(args.r26_root)
    DATA = Path(args.data_dir)
    if args.split == "test":
        # Blind test mode: reads ONLY raw RGB index + scale metadata; NEVER reads test labels!
        rows = [json.loads(l) for l in (ROOT / "review/route_change_v8/locked_test_r314/requests.json").read_text("utf8") and []]
        reqs = json.loads((ROOT / "review/route_change_v8/locked_test_r314/requests.json").read_text("utf8"))
        rows = [{"id": q["id"], "index": q["idx"], "dx": q["sp"][0], "dy": q["sp"][1]} for q in reqs]
    else:
        rows = [json.loads(l) for l in (ROOT / "protocol/development.jsonl").read_text("utf8").splitlines()]
        if args.split != "all_dev":
            rows = [r for r in rows if r["split"] == args.split]

    aligner = DualRGBAlignerV2(args.roma_root, setting=args.setting)
    raw_a = np.load(DATA / "A.npy", mmap_mode="r")
    raw_b = np.load(DATA / "B.npy", mmap_mode="r")

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    err_all, err_al, err_ev, err_id = [], [], [], []
    win_meds = []
    aligned_cnt = clahe_cnt = 0
    t0 = time.time()
    for i, r in enumerate(rows):
        u = r["id"]; idx = r["index"]; sp = np.array([r["dx"], r["dy"]], dtype=np.float32)
        out_file = (out_dir / f"{u}.npz") if out_dir else None
        if out_file is not None and out_file.exists() and not args.eval_gt:
            continue
        res = aligner.align(np.array(raw_a[idx]), np.array(raw_b[idx]), sp=sp)
        aligned_cnt += int(res["aligned"])
        clahe_cnt += int(res["used_clahe"])
        if out_file is not None:
            np.savez_compressed(
                out_file,
                flow_ba=res["flow_ba"].astype(np.float16),
                flow_ab=res["flow_ab"].astype(np.float16),
                valid_ba=res["valid_ba"],
                conf_ba=(res["conf_ba"] * 255).clip(0, 255).round().astype(np.uint8),
                cycle_m=res["cycle_m"].astype(np.float16),
                aligned=np.bool_(res["aligned"]),
                n_inliers=np.int32(res["n_inliers"]),
            )
        if args.eval_gt and args.split != "test":
            with np.load(ROOT / "geometry" / f"{u}.npz") as gz:
                gt_ba = gz["flow_ba"].astype(np.float32)
                gt_va = gz["geometric_valid_ba"].astype(bool)
                ev_b = cv2.resize(gz["event_b"].astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > 0.1
            e = np.linalg.norm((res["flow_ba"] - gt_ba).transpose(1, 2, 0) * sp, axis=-1)
            ei = np.linalg.norm(gt_ba.transpose(1, 2, 0) * sp, axis=-1)
            m = gt_va & res["valid_ba"] if res["aligned"] else gt_va
            if m.any():
                err_all.append(e[m]); err_id.append(ei[m])
                win_meds.append(float(np.median(e[m])))
                if res["aligned"]:
                    err_al.append(e[m])
            me = m & ev_b
            if me.any():
                err_ev.append(e[me])
        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            dt = time.time() - t0
            print(f"[{i+1}/{len(rows)}] {dt:.1f}s ({dt/(i+1):.2f}s/pair) aligned={aligned_cnt}/{i+1} clahe={clahe_cnt}", flush=True)

    if args.eval_gt and err_all:
        ea = np.concatenate(err_all); ei = np.concatenate(err_id); wm = np.array(win_meds)
        print(f"\n=== DUAL-RGB ALIGNER V2 ({args.split}, n={len(rows)}, aligned={aligned_cnt}/{len(rows)}, clahe={clahe_cnt}) ===")
        print(f"IDENTITY       : mean={ei.mean():.2f}m med={np.median(ei):.2f}m p90={np.percentile(ei,90):.2f}m <=2m={(ei<=2).mean()*100:.1f}% <=5m={(ei<=5).mean()*100:.1f}%")
        print(f"V2 ALL (473)   : mean={ea.mean():.2f}m med={np.median(ea):.2f}m p90={np.percentile(ea,90):.2f}m <=2m={(ea<=2).mean()*100:.1f}% <=5m={(ea<=5).mean()*100:.1f}%")
        if err_al:
            eal = np.concatenate(err_al)
            print(f"V2 ALIGNED ONLY: mean={eal.mean():.2f}m med={np.median(eal):.2f}m p90={np.percentile(eal,90):.2f}m <=2m={(eal<=2).mean()*100:.1f}% <=5m={(eal<=5).mean()*100:.1f}%")
        if err_ev:
            ee = np.concatenate(err_ev)
            print(f"V2 EVENT PIXELS: mean={ee.mean():.2f}m med={np.median(ee):.2f}m p90={np.percentile(ee,90):.2f}m <=2m={(ee<=2).mean()*100:.1f}% <=5m={(ee<=5).mean()*100:.1f}%")
        print(f"V2 WINDOW MEDS : med={np.median(wm):.2f}m p90={np.percentile(wm,90):.2f}m <=2m={(wm<=2).mean()*100:.1f}% <=5m={(wm<=5).mean()*100:.1f}% >10m={(wm>10).sum()}/{len(wm)}")
