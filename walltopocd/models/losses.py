"""Metric-Aligned Losses (v3) for WallTopoCD: Unbiased Soft-clDice & Calibrated Hard-Wall/Halo.

Principled fixes over v2:
  1. Eliminates max_pool2d GT dilation bias in SoftClDiceLoss: downsamples BOTH prob and GT
     symmetrically via avg_pool2d (`g = (avg_pool2d(g, 2, 2) >= 0.5).float()`) so tprec strictly
     penalizes over-thick predictions and boosts CL_Corr alongside CL_Comp (`iters=3, w=0.08`).
  2. Eliminates positive double-weighting (`pos_core_weight=1.0`, NOT 1.5 on top of pos_weight=6.0!)
     and calibrates hard-negative & boundary halo weights (`wall_hard_weight=1.8, border_weight=1.5`)
     to suppress unchanged-wall false alarms without hurting Precision/Recall balance!
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel2d(ksize: int, sigma: float, device, dtype):
    ax = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2.0
    g1 = torch.exp(-0.5 * (ax / sigma) ** 2)
    g1 = g1 / g1.sum()
    return (g1[:, None] * g1[None, :])[None, None]


@torch.no_grad()
def compute_structure_tensor_orientation(mask_f: torch.Tensor):
    dev, dt = mask_f.device, torch.float32
    m = mask_f.float()
    g_pre = _gaussian_kernel2d(5, 1.2, dev, dt)
    m_s = F.conv2d(m, g_pre, padding=2)

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev, dtype=dt).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev, dtype=dt).view(1, 1, 3, 3)
    gx = F.conv2d(m_s, kx, padding=1)
    gy = F.conv2d(m_s, ky, padding=1)

    g_avg = _gaussian_kernel2d(9, 2.2, dev, dt)
    jxx = F.conv2d(gx * gx, g_avg, padding=4)
    jyy = F.conv2d(gy * gy, g_avg, padding=4)
    jxy = F.conv2d(gx * gy, g_avg, padding=4)

    c2_raw = jyy - jxx
    s2_raw = -2.0 * jxy
    mag = torch.sqrt(c2_raw * c2_raw + s2_raw * s2_raw + 1e-8)
    c2 = c2_raw / mag
    s2 = s2_raw / mag
    ori_gt = torch.cat([c2, s2], dim=1)

    m_dil = F.max_pool2d(m, kernel_size=5, stride=1, padding=2)
    coh = mag / (jxx + jyy + 1e-4)
    ori_w = ((m_dil > 0.5) & (mag > 1e-3)).float() * coh.clamp(0.0, 1.0)
    return ori_gt, ori_w


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftClDiceLoss(nn.Module):
    """Unbiased area-matched Soft-clDice at 256x256 (zero max_pool2d GT dilation!)."""
    def __init__(self, iters: int = 3, smooth: float = 1.0):
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    def forward(self, logit: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logit.float())
        g = target.float()
        v = valid.float()
        if p.shape[-1] > 256:
            p = F.avg_pool2d(p, kernel_size=2, stride=2)
            g = (F.avg_pool2d(g, kernel_size=2, stride=2) >= 0.5).float()
            v = (F.avg_pool2d(v, kernel_size=2, stride=2) > 0.5).float()
        p = p * v
        g = g * v
        if g.sum() < 5.0:
            return p.sum() * 0.0
        skel_p = soft_skeletonize(p, self.iters)
        skel_g = soft_skeletonize(g, self.iters)
        tprec = (skel_p * g).sum() + self.smooth
        tprec = tprec / (skel_p.sum() + self.smooth)
        tsens = (skel_g * p).sum() + self.smooth
        tsens = tsens / (skel_g.sum() + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-6)
        return 1.0 - cl_dice


def weighted_bce_dice_loss(
    logit: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    pixel_weight: torch.Tensor = None,
    pos_weight: float = 6.0,
    dice_weight: float = 1.0,
) -> torch.Tensor:
    l = logit.float()
    t = target.float()
    v = valid.float()
    pw = torch.tensor(pos_weight, device=l.device, dtype=torch.float32)
    bce_map = F.binary_cross_entropy_with_logits(l, t, pos_weight=pw, reduction="none")
    w = v if pixel_weight is None else (v * pixel_weight.float())
    bce = (bce_map * w).sum() / w.sum().clamp_min(1.0)

    if dice_weight <= 0.0 or (t * v).sum() < 8.0:
        return bce

    prob = torch.sigmoid(l) * v
    gt = t * v
    inter = (prob * gt).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + gt.sum() + 1.0)
    return bce + dice_weight * dice


def orientation_cosine_loss(pred_ori: torch.Tensor, gt_ori: torch.Tensor, ori_w: torch.Tensor) -> torch.Tensor:
    p = F.normalize(pred_ori.float(), dim=1, eps=1e-5)
    g = gt_ori.float()
    w = ori_w.float()
    if w.sum() < 4.0:
        return p.sum() * 0.0
    cos = (p * g).sum(dim=1, keepdim=True)
    return ((1.0 - cos) * w).sum() / w.sum().clamp_min(1.0)


class WallTopoCriterion(nn.Module):
    """Unified calibrated MATL loss supporting both Pure (BCD) and SCD modes."""
    def __init__(
        self,
        use_ab_labels: bool = True,
        use_cldice: bool = True,
        pos_weight: float = 6.0,
        wall_hard_weight: float = 1.8,
        border_weight: float = 1.5,
        pos_core_weight: float = 1.0,
        cldice_weight: float = 0.08,
        cldice_iters: int = 3,
        use_ori_loss: bool = True,
    ):
        super().__init__()
        self.use_ab_labels = use_ab_labels
        self.use_cldice = use_cldice
        self.use_ori_loss = use_ori_loss
        self.pos_weight = pos_weight
        self.wall_hard_weight = wall_hard_weight
        self.border_weight = border_weight
        self.pos_core_weight = pos_core_weight
        self.cldice_weight = cldice_weight
        self.cldice = SoftClDiceLoss(iters=cldice_iters)

    @torch.no_grad()
    def _build_change_weights(self, gt_c, valid_c, gt_a=None, gt_b=None):
        w = torch.ones_like(gt_c, dtype=torch.float32)
        if self.pos_core_weight > 1.0 and gt_c.sum() > 0:
            w = torch.where(gt_c > 0.5, torch.full_like(w, self.pos_core_weight), w)
        if self.border_weight > 1.0 and gt_c.sum() > 0:
            c_d2 = F.max_pool2d(gt_c, kernel_size=5, stride=1, padding=2)
            border = (c_d2 > 0.5) & (gt_c < 0.5)
            w = torch.where(border, torch.maximum(w, torch.full_like(w, self.border_weight)), w)
        if self.wall_hard_weight > 1.0 and self.use_ab_labels and gt_a is not None and gt_b is not None:
            union_w = ((gt_a > 0.5) | (gt_b > 0.5)).float()
            union_d = F.max_pool2d(union_w, kernel_size=5, stride=1, padding=2)
            unch_wall = (union_d > 0.5) & (gt_c < 0.5)
            w = torch.where(unch_wall, torch.maximum(w, torch.full_like(w, self.wall_hard_weight)), w)
        return w * valid_c

    def forward(self, out: dict, batch: dict, epoch: int = 0):
        gt_c = batch["label"].float()
        valid_c = batch["valid"].float()
        gt_a = batch.get("label_A")
        gt_b = batch.get("label_B")
        val_a = batch.get("valid_A")
        val_b = batch.get("valid_B")

        if gt_a is not None:
            gt_a = gt_a.float()
            val_a = val_a.float()
        if gt_b is not None:
            gt_b = gt_b.float()
            val_b = val_b.float()

        px_w = self._build_change_weights(gt_c, valid_c, gt_a, gt_b)
        loss_main = weighted_bce_dice_loss(
            out["logit_chg"], gt_c, valid_c,
            pixel_weight=px_w, pos_weight=self.pos_weight, dice_weight=1.0,
        )

        loss_ds = gt_c.sum() * 0.0
        if "logit_chg_128" in out:
            c128 = (F.avg_pool2d(gt_c, 4, 4) >= 0.25).float()
            v128 = (F.avg_pool2d(valid_c, 4, 4) > 0.5).float()
            loss_ds = 0.25 * weighted_bce_dice_loss(
                out["logit_chg_128"], c128, v128, pos_weight=self.pos_weight, dice_weight=0.75,
            )

        loss_cl = gt_c.sum() * 0.0
        if self.use_cldice and epoch >= 2:
            ramp = min(1.0, (epoch - 1) / 5.0)
            loss_cl = (self.cldice_weight * ramp) * self.cldice(out["logit_chg"], gt_c, valid_c)

        loss_dir = gt_c.sum() * 0.0
        loss_wall = gt_c.sum() * 0.0
        loss_ori = gt_c.sum() * 0.0

        if self.use_ab_labels and gt_a is not None and gt_b is not None:
            c_dis = ((gt_c > 0.5) & (gt_a > 0.5) & (gt_b < 0.5)).float()
            c_app = ((gt_c > 0.5) & (gt_b > 0.5) & (gt_a < 0.5)).float()
            if "logit_dis" in out:
                loss_dir = loss_dir + 0.30 * weighted_bce_dice_loss(
                    out["logit_dis"], c_dis, valid_c, pos_weight=self.pos_weight, dice_weight=0.8,
                )
            if "logit_app" in out:
                loss_dir = loss_dir + 0.30 * weighted_bce_dice_loss(
                    out["logit_app"], c_app, valid_c, pos_weight=self.pos_weight, dice_weight=0.8,
                )
            if "wall_logit_A" in out:
                loss_wall = loss_wall + 0.35 * weighted_bce_dice_loss(
                    out["wall_logit_A"], gt_a, val_a, pos_weight=4.0, dice_weight=1.0,
                )
            if "wall_logit_B" in out:
                loss_wall = loss_wall + 0.35 * weighted_bce_dice_loss(
                    out["wall_logit_B"], gt_b, val_b, pos_weight=4.0, dice_weight=1.0,
                )
            if self.use_ori_loss and "ori_A" in out and "ori_B" in out:
                ga128 = F.max_pool2d(gt_a * val_a, 4, 4)
                gb128 = F.max_pool2d(gt_b * val_b, 4, 4)
                oa_gt, oa_w = compute_structure_tensor_orientation(ga128)
                ob_gt, ob_w = compute_structure_tensor_orientation(gb128)
                loss_ori = 0.15 * (
                    orientation_cosine_loss(out["ori_A"], oa_gt, oa_w)
                    + orientation_cosine_loss(out["ori_B"], ob_gt, ob_w)
                )
        else:
            if self.use_ori_loss and "ori_chg" in out:
                gc128 = F.max_pool2d(gt_c * valid_c, 4, 4)
                oc_gt, oc_w = compute_structure_tensor_orientation(gc128)
                loss_ori = 0.15 * orientation_cosine_loss(out["ori_chg"], oc_gt, oc_w)

        total = loss_main + loss_ds + loss_cl + loss_dir + loss_wall + loss_ori
        logs = {
            "total": float(total.detach()),
            "main": float(loss_main.detach()),
            "cldice": float(loss_cl.detach()),
            "dir": float(loss_dir.detach()),
            "wall": float(loss_wall.detach()),
            "ori": float(loss_ori.detach()),
        }
        return total, logs
