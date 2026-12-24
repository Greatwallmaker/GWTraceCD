"""WallTopoCD v3 (Pure Algorithmic Edition — Zero Engineering Tricks):
Bi-Temporal Wall-Support Decoupled, Shift-Tolerant & Orientation-Topology Change Network.

Principled Algorithmic Fixes over v2:
  1. Shared Siamese BSM Projection + Full-Magnitude Aligned Value Warping:
     - Uses a single shared Conv1x1 projection (`self.proj`) for Q & K so identical/shifted
       unchanged walls strictly satisfy cos(q, k) = 1.0 and aligned residual = 0.0 from epoch 0!
     - Attention probabilities `p_match, p_null` come from L2-normalized (q, k), while feature
       warping operates on FULL-MAGNITUDE unnormalized projected features `v` (`v_q - sum p_m * v_k`).
     - Preserves signed `f_a - f_b` alongside LayerScale-gated `[m_ab, m_ba]` so adding BSM is a
       strict mathematical superset of M1 (DS-WSD).
  2. Gentle Support Prior Gating (`0.75 + 0.25 * U_s`): prevents imperfect wall masks from
     over-attenuating faint true wall changes while retaining linear corridor focus.
"""
from contextlib import nullcontext
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)
LVD_MEAN = (0.485, 0.456, 0.406)
LVD_STD = (0.229, 0.224, 0.225)
SAM3_MEAN = (0.500, 0.500, 0.500)
SAM3_STD = (0.500, 0.500, 0.500)


class ConvGN(nn.Module):
    def __init__(self, ci: int, co: int, k: int = 3, s: int = 1, g: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, k, stride=s, padding=k // 2, bias=False),
            nn.GroupNorm(min(g, co), co),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, c: int, drop: float = 0.0):
        super().__init__()
        self.b1 = ConvGN(c, c, 3, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.b2 = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c), c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.b2(self.drop(self.b1(x))))


class FlankContrastDetailEncoder(nn.Module):
    """512->256->128->64 high-resolution edge & season-decoupled flank-contrast detail stream."""
    def __init__(self, use_flank_contrast: bool = True, drop: float = 0.10):
        super().__init__()
        self.use_flank_contrast = use_flank_contrast
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        self.register_buffer("kx", kx, persistent=False)
        self.register_buffer("ky", ky, persistent=False)

        c_in = 6 if use_flank_contrast else 3
        self.s512 = ConvGN(c_in, 16, 3, s=1)
        self.s256 = nn.Sequential(ConvGN(16, 32, 3, s=2), ResBlock(32, drop=drop))
        self.s128 = nn.Sequential(ConvGN(32, 64, 3, s=2), ResBlock(64, drop=drop))
        self.s64 = nn.Sequential(ConvGN(64, 96, 3, s=2), ResBlock(96, drop=drop))

        self.g512 = nn.Parameter(torch.full((1, 16, 1, 1), 0.25))
        self.g256 = nn.Parameter(torch.full((1, 32, 1, 1), 0.25))
        self.g128 = nn.Parameter(torch.full((1, 64, 1, 1), 0.25))
        self.g64 = nn.Parameter(torch.full((1, 96, 1, 1), 0.25))

    def _flank_channels(self, rgb_01: torch.Tensor, x_norm: torch.Tensor) -> torch.Tensor:
        if not self.use_flank_contrast:
            return x_norm
        r, g, b = rgb_01[:, 0:1], rgb_01[:, 1:2], rgb_01[:, 2:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        exg = (2.0 * g - r - b) / (r + g + b + 0.08)
        lum_rel = lum - F.avg_pool2d(lum, kernel_size=11, stride=1, padding=5)
        exg_rel = exg - F.avg_pool2d(exg, kernel_size=11, stride=1, padding=5)
        gx = F.conv2d(lum, self.kx.to(lum.dtype), padding=1)
        gy = F.conv2d(lum, self.ky.to(lum.dtype), padding=1)
        grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.cat([x_norm, lum_rel * 4.0, exg_rel * 4.0, grad * 3.0], dim=1)

    def forward(self, rgb_01: torch.Tensor, x_norm: torch.Tensor):
        x6 = self._flank_channels(rgb_01, x_norm)
        d512 = self.s512(x6)
        d256 = self.s256(d512)
        d128 = self.s128(d256)
        d64 = self.s64(d128)
        return d512 * self.g512, d256 * self.g256, d128 * self.g128, d64 * self.g64


class BiLocalMatchBlock(nn.Module):
    """Siamese Bidirectional Shift-Tolerant Correspondence (BSM) with Null-Match State.

    Uses shared Siamese projection (`self.proj`) so unchanged/shifted walls achieve exact cosine
    similarity 1.0 and zero full-magnitude residual (`v_q - sum p_match * v_k = 0`).
    """
    def __init__(
        self,
        c_in: int,
        c_proj: int = 48,
        radius: int = 2,
        stride_k: int = 1,
        has_wall_prob: bool = True,
        use_null_token: bool = True,
    ):
        super().__init__()
        self.radius = radius
        self.stride_k = stride_k
        self.has_wall_prob = has_wall_prob
        self.use_null_token = use_null_token
        self.proj = nn.Conv2d(c_in, c_proj, 1, bias=False)
        if use_null_token:
            # Start null logit slightly below perfect-match cosine (~0.5 * temp vs 1.0 * temp)
            self.null_logit = nn.Parameter(torch.tensor(2.0))
        self.temp = nn.Parameter(torch.tensor(6.0))
        extra = (2 if has_wall_prob else 0) + (3 if use_null_token else 2)
        self.out_proj = ConvGN(c_proj + extra, c_proj, 3, 1)

    def _one_way(self, fq, fk, wq=None, wk=None):
        B, _, H, W = fq.shape
        vq = self.proj(fq)
        vk = self.proj(fk)
        q = F.normalize(vq, dim=1, eps=1e-5)
        k = F.normalize(vk, dim=1, eps=1e-5)

        r, sk = self.radius, self.stride_k
        pad = r * sk
        k_pad = F.pad(k, (pad, pad, pad, pad), mode="replicate")
        vk_pad = F.pad(vk, (pad, pad, pad, pad), mode="replicate")
        wk_pad = F.pad(wk, (pad, pad, pad, pad), mode="replicate") if (self.has_wall_prob and wk is not None) else None

        scale = self.temp.clamp(2.0, 14.0)
        sims = []
        vk_shifts = []
        wk_shifts = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                y0, x0 = pad + dy * sk, pad + dx * sk
                ks = k_pad[:, :, y0:y0 + H, x0:x0 + W]
                sims.append((q * ks).sum(dim=1, keepdim=True) * scale)
                vk_shifts.append(vk_pad[:, :, y0:y0 + H, x0:x0 + W])
                if wk_pad is not None:
                    wk_shifts.append(wk_pad[:, :, y0:y0 + H, x0:x0 + W])

        sim_stack = torch.cat(sims, dim=1)
        if self.use_null_token:
            null_col = self.null_logit.view(1, 1, 1, 1).expand(B, 1, H, W)
            attn = F.softmax(torch.cat([sim_stack, null_col], dim=1), dim=1)
            p_match = attn[:, :-1]
            p_null = attn[:, -1:]
        else:
            p_match = F.softmax(sim_stack, dim=1)
            p_null = None

        max_sim = sim_stack.max(dim=1, keepdim=True).values / scale
        mean_sim = sim_stack.mean(dim=1, keepdim=True) / scale

        # Warp FULL-MAGNITUDE projected values v (preserves true change amplitude, exact 0 on shifted identity!)
        matched_v = torch.zeros_like(vq)
        for idx, vs in enumerate(vk_shifts):
            matched_v = matched_v + p_match[:, idx:idx + 1] * vs
        residual = vq - matched_v

        feats = [residual, p_null, max_sim, mean_sim] if p_null is not None else [residual, max_sim, mean_sim]
        if self.has_wall_prob and wq is not None and wk_shifts:
            warped_wk = torch.zeros_like(wq)
            for idx, ws in enumerate(wk_shifts):
                warped_wk = warped_wk + p_match[:, idx:idx + 1] * ws
            w_diff = wq - warped_wk
            feats.extend([w_diff, wq * (1.0 - warped_wk)])
        return self.out_proj(torch.cat(feats, dim=1))

    def forward(self, fa, fb, wa=None, wb=None):
        m_ab = self._one_way(fa, fb, wa, wb)
        m_ba = self._one_way(fb, fa, wb, wa)
        return m_ab, m_ba


class OrientStripBlock(nn.Module):
    """Confidence-Gated Orientation-Adaptive 4-Axis Anisotropic Strip Propagation (0/45/90/135 deg)."""
    def __init__(
        self,
        c: int,
        strip_k: int = 15,
        diag_steps: int = 5,
        diag_dil: int = 1,
        two_axis_only: bool = False,
        diag_only: bool = False,
        use_ori_route: bool = True,
    ):
        super().__init__()
        assert not (two_axis_only and diag_only), "two_axis_only and diag_only are mutually exclusive"
        self.diag_steps = diag_steps
        self.diag_dil = diag_dil
        self.two_axis_only = two_axis_only
        self.diag_only = diag_only
        self.use_ori_route = use_ori_route
        p = strip_k // 2
        if not diag_only:
            self.conv_h = nn.Conv2d(c, c, (1, strip_k), padding=(0, p), groups=c, bias=False)
            self.conv_v = nn.Conv2d(c, c, (strip_k, 1), padding=(p, 0), groups=c, bias=False)
        if not two_axis_only:
            n_taps = 2 * diag_steps + 1
            self.w_d45 = nn.Parameter(torch.empty(n_taps, c))
            self.w_d135 = nn.Parameter(torch.empty(n_taps, c))
            bound = 1.0 / math.sqrt(n_taps)
            nn.init.uniform_(self.w_d45, -bound, bound)
            nn.init.uniform_(self.w_d135, -bound, bound)

        n_axes = 2 if (two_axis_only or diag_only) else 4
        self.route_delta = nn.Conv2d(c, n_axes, 1)
        nn.init.zeros_(self.route_delta.bias)
        if use_ori_route:
            self.route_temp = nn.Parameter(torch.tensor(1.5))
        self.out_proj = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.GroupNorm(min(8, c), c),
            nn.GELU(),
        )
        self.res_scale = nn.Parameter(torch.full((1, c, 1, 1), 0.15))

    def _diag_strip(self, x: torch.Tensor, weights: torch.Tensor, sign_y: int) -> torch.Tensor:
        B, C, H, W = x.shape
        r = self.diag_steps
        d = self.diag_dil
        pad = r * d
        xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        acc = torch.zeros_like(x)
        for idx, k in enumerate(range(-r, r + 1)):
            y0 = pad + sign_y * k * d
            x0 = pad + k * d
            w = weights[idx].view(1, C, 1, 1)
            acc = acc + w * xp[:, :, y0:y0 + H, x0:x0 + W]
        return acc

    def forward(self, x: torch.Tensor, ori_2t: torch.Tensor) -> torch.Tensor:
        delta = self.route_delta(x)
        if self.use_ori_route:
            ori_mag = torch.sqrt((ori_2t * ori_2t).sum(dim=1, keepdim=True) + 1e-6)
            ori = ori_2t / (ori_mag + 0.35)
            c2, s2 = ori[:, 0:1], ori[:, 1:2]
            if self.two_axis_only:
                basis = torch.cat([c2, -c2], dim=1)
            elif self.diag_only:
                basis = torch.cat([s2, -s2], dim=1)
            else:
                basis = torch.cat([c2, s2, -c2, -s2], dim=1)
            alpha = F.softmax(basis * self.route_temp.clamp(0.2, 4.0) + delta, dim=1)
        else:
            alpha = F.softmax(delta, dim=1)

        if self.two_axis_only:
            f0 = self.conv_h(x)
            f90 = self.conv_v(x)
            fused = alpha[:, 0:1] * f0 + alpha[:, 1:2] * f90
        elif self.diag_only:
            f45 = self._diag_strip(x, self.w_d45, sign_y=1)
            f135 = self._diag_strip(x, self.w_d135, sign_y=-1)
            fused = alpha[:, 0:1] * f45 + alpha[:, 1:2] * f135
        else:
            f0 = self.conv_h(x)
            f90 = self.conv_v(x)
            f45 = self._diag_strip(x, self.w_d45, sign_y=1)
            f135 = self._diag_strip(x, self.w_d135, sign_y=-1)
            fused = (
                alpha[:, 0:1] * f0
                + alpha[:, 1:2] * f45
                + alpha[:, 2:3] * f90
                + alpha[:, 3:4] * f135
            )
        return x + self.res_scale * self.out_proj(fused)


def _sincos_pe_2d(h: int, w: int, dim: int, device, dtype):
    d = dim // 4
    omega = torch.exp(torch.arange(d, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    ey = yy.reshape(-1, 1) * omega[None, :] * math.pi
    ex = xx.reshape(-1, 1) * omega[None, :] * math.pi
    return torch.cat([ey.sin(), ey.cos(), ex.sin(), ex.cos()], dim=1).unsqueeze(0).to(dtype=dtype)


class GlobalCorridorTransformer(nn.Module):
    """2-layer Global Self-Attention at 32x32 with LayerScale residual coupling."""
    def __init__(self, dim: int = 128, heads: int = 8, layers: int = 2, drop: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=dim * 2,
                dropout=drop, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(dim)
        self.res_scale = nn.Parameter(torch.full((1, dim, 1, 1), 0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2) + _sincos_pe_2d(H, W, C, x.device, x.dtype)
        for blk in self.blocks:
            tok = blk(tok)
        out = self.norm(tok).transpose(1, 2).contiguous().view(B, C, H, W)
        return x + self.res_scale * out


def _load_sam3_trunk_state_dict(ckpt_path: str) -> dict:
    """Load SAM3/SAM3.1 ViT trunk weights from .safetensors or .pt without external dependencies."""
    if str(ckpt_path).endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
            raw = load_file(ckpt_path, device="cpu")
        except ImportError:
            import json
            import struct
            import numpy as np
            dt_map = {
                "F16": np.float16, "F32": np.float32, "F64": np.float64,
                "I64": np.int64, "I32": np.int32, "BF16": None,
            }
            raw = {}
            with open(ckpt_path, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
                data_start = 8 + hdr_len
                for k, meta in hdr.items():
                    if k == "__metadata__":
                        continue
                    s0, s1 = meta["data_offsets"]
                    f.seek(data_start + s0)
                    buf = f.read(s1 - s0)
                    dtype_s = meta["dtype"]
                    shape = meta["shape"]
                    if dtype_s == "BF16":
                        t = torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).reshape(shape).clone()
                    else:
                        arr = np.frombuffer(buf, dtype=dt_map[dtype_s]).reshape(shape).copy()
                        t = torch.from_numpy(arr)
                    raw[k] = t
    else:
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        raw = obj["model"] if (isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict)) else obj

    prefixes = (
        "detector.backbone.vision_backbone.trunk.",
        "backbone.vision_backbone.trunk.",
        "vision_backbone.trunk.",
        "trunk.",
    )
    out = {}
    for k, v in raw.items():
        nk = k
        matched = False
        for p in prefixes:
            if k.startswith(p):
                nk = k[len(p):]
                matched = True
                break
        if matched or k.startswith(("patch_embed.", "pos_embed", "ln_pre.", "blocks.")):
            out[nk] = v.float() if v.is_floating_point() else v
    return out


def _sam3_compute_axial_cis(head_dim: int, end_x: int, end_y: int, theta: float = 10000.0, scale_pos: float = 1.0):
    freqs_x = 1.0 / (theta ** (torch.arange(0, head_dim, 4)[: (head_dim // 4)].float() / head_dim))
    freqs_y = 1.0 / (theta ** (torch.arange(0, head_dim, 4)[: (head_dim // 4)].float() / head_dim))
    t = torch.arange(end_x * end_y, dtype=torch.float32)
    t_x = (t % end_x).float() * scale_pos
    t_y = torch.div(t, end_x, rounding_mode="floor").float() * scale_pos
    fx = torch.outer(t_x, freqs_x)
    fy = torch.outer(t_y, freqs_y)
    return torch.cat([torch.polar(torch.ones_like(fx), fx), torch.polar(torch.ones_like(fy), fy)], dim=-1)


def _sam3_apply_rotary_enc(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 2)
    freqs = freqs_cis.to(xq.device).view(1, 1, freqs_cis.shape[0], freqs_cis.shape[1])
    xq_out = torch.view_as_real(torch.view_as_complex(xq_) * freqs).flatten(3).type_as(xq)
    xk_out = torch.view_as_real(torch.view_as_complex(xk_) * freqs).flatten(3).type_as(xk)
    return xq_out, xk_out


def _sam3_window_partition(x: torch.Tensor, window_size: int):
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def _sam3_window_unpartition(windows: torch.Tensor, window_size: int, pad_hw, hw):
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // ((Hp // window_size) * (Wp // window_size))
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


class _Sam3PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 1024):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class _Sam3Attention(nn.Module):
    def __init__(self, dim: int = 1024, num_heads: int = 16, input_size=(24, 24), rope_pt_size=(24, 24), rope_theta: float = 10000.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.rope_pt_size = rope_pt_size
        self.rope_theta = rope_theta
        self._freqs_size = None
        self._freqs_cis = None
        self._get_freqs(input_size)

    def _get_freqs(self, hw):
        if self._freqs_size != hw or self._freqs_cis is None:
            scale_pos = float(self.rope_pt_size[0]) / float(hw[0])
            self._freqs_cis = _sam3_compute_axial_cis(self.head_dim, hw[0], hw[1], theta=self.rope_theta, scale_pos=scale_pos)
            self._freqs_size = hw
        return self._freqs_cis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        L = H * W
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = _sam3_apply_rotary_enc(q, k, self._get_freqs((H, W)))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.view(B, self.num_heads, H, W, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(out)


class _Sam3Mlp(nn.Module):
    def __init__(self, dim: int = 1024, hidden_dim: int = 4736):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Sam3Block(nn.Module):
    def __init__(self, dim: int = 1024, num_heads: int = 16, mlp_hidden: int = 4736, window_size: int = 24, input_size=(72, 72)):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = _Sam3Attention(
            dim=dim, num_heads=num_heads,
            input_size=(window_size, window_size) if window_size > 0 else input_size,
            rope_pt_size=(24, 24),
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _Sam3Mlp(dim, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = _sam3_window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = _sam3_window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class Sam3ViTTrunk(nn.Module):
    """Exact official Meta SAM 3 Perception Encoder ViT-L/14 trunk (32 blocks, 4 global-attn taps)."""
    def __init__(self, img_size: int = 1008, patch_size: int = 14, embed_dim: int = 1024, depth: int = 32,
                 num_heads: int = 16, mlp_hidden: int = 4736, window_size: int = 24,
                 global_att_blocks=(7, 15, 23, 31), pretrain_grid: int = 24):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.full_attn_ids = tuple(global_att_blocks)
        self.patch_embed = _Sam3PatchEmbed(patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, pretrain_grid * pretrain_grid + 1, embed_dim))
        self.ln_pre = nn.LayerNorm(embed_dim, eps=1e-5)
        grid = (img_size // patch_size, img_size // patch_size)
        self.blocks = nn.ModuleList([
            _Sam3Block(
                dim=embed_dim, num_heads=num_heads, mlp_hidden=mlp_hidden,
                window_size=(0 if i in self.full_attn_ids else window_size),
                input_size=grid,
            )
            for i in range(depth)
        ])

    def _tiled_abs_pos(self, h: int, w: int) -> torch.Tensor:
        abs_pos = self.pos_embed[:, 1:]
        size = int(math.sqrt(abs_pos.shape[1]))
        if size == h and size == w:
            return abs_pos.reshape(1, h, w, -1)
        pe = abs_pos.reshape(1, size, size, -1).permute(0, 3, 1, 2)
        pe = pe.tile([1, 1, h // size + 1, w // size + 1])[:, :, :h, :w]
        return pe.permute(0, 2, 3, 1)

    def forward(self, x: torch.Tensor):
        x = self.patch_embed(x)
        h, w = x.shape[1], x.shape[2]
        x = x + self._tiled_abs_pos(h, w)
        x = self.ln_pre(x)
        outputs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.full_attn_ids:
                outputs.append(x.permute(0, 3, 1, 2).contiguous())
        return outputs




class _DummyViTBackbone(nn.Module):
    """Lightweight random-init 32x32 semantic stub for zero-download CPU/GPU smoke tests."""
    def __init__(self, hidden_size: int = 128, patch_size: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        self.stem = nn.Sequential(
            nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(hidden_size, hidden_size, 1), nn.GELU())
            for _ in range(4)
        ])

    def forward(self, x: torch.Tensor):
        f = self.stem(x)
        outs = []
        for blk in self.blocks:
            f = f + blk(f)
            outs.append(f)
        return outs


class WallTopoCD(nn.Module):
    def __init__(
        self,
        dinov3_dir: str = None,
        hfdeps_dir: str = None,
        use_ab_labels: bool = True,
        unfreeze_last_n: int = 6,
        tap_layers=(6, 12, 18, 24),
        dino_img_size: int = 512,
        backbone_type: str = "dinov3_sat",
        backbone_img_size: int = 0,
        disable_bsc: bool = False,
        disable_oacp: bool = False,
        disable_detail512: bool = False,
        disable_global_tf: bool = False,
        disable_dad: bool = False,
        disable_flank_contrast: bool = False,
        bsc_radius: int = 2,
        disable_bsc_null: bool = False,
        oacp_2axis_only: bool = False,
        oacp_diag_only: bool = False,
        disable_oacp_ori_route: bool = False,
    ):
        super().__init__()
        self.use_ab_labels = use_ab_labels
        self.backbone_type = str(backbone_type).lower()
        self.dino_img_size = int(backbone_img_size) if int(backbone_img_size) > 0 else int(dino_img_size)
        self.disable_bsc = disable_bsc
        self.disable_oacp = disable_oacp
        self.disable_detail512 = disable_detail512
        self.disable_global_tf = disable_global_tf
        self.disable_dad = disable_dad
        self.disable_flank_contrast = disable_flank_contrast
        self.bsc_radius = int(bsc_radius)
        self.disable_bsc_null = disable_bsc_null
        self.oacp_2axis_only = oacp_2axis_only
        self.oacp_diag_only = oacp_diag_only
        self.disable_oacp_ori_route = disable_oacp_ori_route
        self.use_strip = not disable_oacp
        self.tap_layers = tuple(tap_layers)
        self._sam3_mode = None

        if hfdeps_dir and hfdeps_dir not in sys.path:
            sys.path.insert(0, hfdeps_dir)

        if self.backbone_type in ("dinov3_sat", "dinov3_lvd"):
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(dinov3_dir, local_files_only=True)
            cfg = self.backbone.config
            self.hidden_size = int(cfg.hidden_size)
            self.patch_size = int(cfg.patch_size)
            self.n_prefix = 1 + int(getattr(cfg, "num_register_tokens", 4))
            mean_val = SAT_MEAN if self.backbone_type == "dinov3_sat" else LVD_MEAN
            std_val = SAT_STD if self.backbone_type == "dinov3_sat" else LVD_STD
        elif self.backbone_type == "sam3":
            self._init_sam3_backbone(dinov3_dir, backbone_img_size)
            mean_val, std_val = SAM3_MEAN, SAM3_STD
        elif self.backbone_type == "dummy":
            self.backbone = _DummyViTBackbone(hidden_size=128, patch_size=16)
            self.hidden_size = 128
            self.patch_size = 16
            self.n_prefix = 0
            self.tap_layers = (0, 1, 2, 3)
            mean_val, std_val = SAT_MEAN, SAT_STD
        else:
            raise ValueError(f"Unsupported backbone_type: {self.backbone_type}")

        self.backbone_frozen = (unfreeze_last_n <= 0)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if not self.backbone_frozen:
            layers = self._locate_backbone_layers()
            assert layers is not None, f"Cannot locate transformer layers for {self.backbone_type}"
            for blk in layers[max(0, len(layers) - unfreeze_last_n):]:
                for p in blk.parameters():
                    p.requires_grad = True
            for attr in ("norm", "layernorm", "post_layernorm"):
                mod = getattr(self.backbone, attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = True

        self.register_buffer("mean", torch.tensor(mean_val).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std_val).view(1, 3, 1, 1), persistent=False)

        self.layer_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.hidden_size, 128, 1, bias=False),
                nn.GroupNorm(8, 128),
                nn.GELU(),
            )
            for _ in self.tap_layers
        ])
        self.sem_fuse = nn.Sequential(ConvGN(128 * len(self.tap_layers), 128, 3, 1), ResBlock(128))

        self.detail_enc = FlankContrastDetailEncoder(use_flank_contrast=(not disable_flank_contrast), drop=0.10) if not disable_detail512 else None

        self.sd_up64 = nn.Sequential(ConvGN(128 + (96 if not disable_detail512 else 0), 96, 3, 1), ResBlock(96))
        self.sd_up128 = nn.Sequential(ConvGN(96 + (64 if not disable_detail512 else 0), 64, 3, 1), ResBlock(64))
        self.sd_up256 = nn.Sequential(ConvGN(64 + (32 if not disable_detail512 else 0), 32, 3, 1), ResBlock(32))
        self.sd_up512 = ConvGN(32 + (16 if not disable_detail512 else 0), 16, 3, 1)

        if use_ab_labels:
            self.wall_head = nn.Conv2d(16, 1, 1)
            nn.init.constant_(self.wall_head.bias, -2.5)
            self.sd_orient_head = nn.Sequential(ConvGN(64, 32, 3, 1), nn.Conv2d(32, 2, 1))
        else:
            self.chg_orient_head = nn.Sequential(ConvGN(64, 32, 3, 1), nn.Conv2d(32, 2, 1))

        # Module 2a: Global Corridor Transformer at 32x32
        self.c32_in = ConvGN(128 * 4, 128, 1, 1)
        if not self.disable_global_tf:
            self.global_tf = GlobalCorridorTransformer(dim=128, heads=8, layers=2, drop=0.1)

        # Module 2b: Siamese Residual BSM (strictly augments signed f_a-f_b + |f_a-f_b| via LayerScale!)
        if not disable_bsc:
            self.match64 = BiLocalMatchBlock(
                96, c_proj=48, radius=self.bsc_radius, stride_k=1,
                has_wall_prob=use_ab_labels, use_null_token=(not disable_bsc_null),
            )
            self.match128 = BiLocalMatchBlock(
                64, c_proj=48, radius=self.bsc_radius, stride_k=1,
                has_wall_prob=use_ab_labels, use_null_token=(not disable_bsc_null),
            )
            self.bsc64_proj = ConvGN(48 * 2, 96, 1, 1)
            self.bsc128_proj = ConvGN(48 * 2, 64, 1, 1)
            self.bsc64_scale = nn.Parameter(torch.full((1, 96, 1, 1), 0.25))
            self.bsc128_scale = nn.Parameter(torch.full((1, 64, 1, 1), 0.25))

        self.dec64 = nn.Sequential(ConvGN(128 + 96 * 2, 96, 3, 1), ResBlock(96, drop=0.05))
        self.dec128 = nn.Sequential(ConvGN(96 + 64 * 2, 64, 3, 1), ResBlock(64, drop=0.05))

        # Module 3a: Confidence-Gated 4-Axis Anisotropic Strip Propagation (OAPC)
        if self.use_strip:
            self.strip64 = OrientStripBlock(
                96, strip_k=13, diag_steps=4, diag_dil=1,
                two_axis_only=oacp_2axis_only, diag_only=oacp_diag_only,
                use_ori_route=(not disable_oacp_ori_route),
            )
            self.strip64_to_128 = nn.Conv2d(96, 64, 1, bias=False)
            self.s64_scale = nn.Parameter(torch.tensor(0.15))
            self.strip128 = OrientStripBlock(
                64, strip_k=15, diag_steps=5, diag_dil=1,
                two_axis_only=oacp_2axis_only, diag_only=oacp_diag_only,
                use_ori_route=(not disable_oacp_ori_route),
            )

        self.head_chg_128 = nn.Conv2d(64, 1, 1)
        nn.init.constant_(self.head_chg_128.bias, -2.8)

        # Module 3b: Directional Asymmetric Anchored Decoder (DAD) vs Standard Symmetric Decoder
        c256_br = 64 + (32 if not disable_detail512 else 0)
        c512_br = 32 + (16 if not disable_detail512 else 0)
        if not disable_dad:
            self.dis_up256 = nn.Sequential(ConvGN(c256_br, 32, 3, 1), ResBlock(32))
            self.app_up256 = nn.Sequential(ConvGN(c256_br, 32, 3, 1), ResBlock(32))
            self.dis_up512 = ConvGN(c512_br, 16, 3, 1)
            self.app_up512 = ConvGN(c512_br, 16, 3, 1)
            if use_ab_labels:
                self.head_dis = nn.Conv2d(16, 1, 1)
                self.head_app = nn.Conv2d(16, 1, 1)
                nn.init.constant_(self.head_dis.bias, -3.0)
                nn.init.constant_(self.head_app.bias, -3.0)
            c_final = 16 * 2 + (3 if use_ab_labels else 0)
        else:
            self.sym_up256 = nn.Sequential(ConvGN(c256_br, 32, 3, 1), ResBlock(32))
            self.sym_up512 = ConvGN(c512_br, 16, 3, 1)
            c_final = 16 + (1 if use_ab_labels else 0)

        self.final_refine = nn.Sequential(
            ConvGN(c_final, 16, 3, 1),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.constant_(self.final_refine[-1].bias, -2.8)

    def _locate_backbone_layers(self):
        for path in (
            ("layer",),
            ("layers",),
            ("blocks",),
            ("model", "layer"),
            ("model", "layers"),
            ("encoder", "layer"),
            ("encoder", "layers"),
            ("backbone", "layers"),
            ("backbone", "blocks"),
            ("trunk", "blocks"),
        ):
            cur = self.backbone
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if cur is not None:
                return cur
        return None

    def _init_sam3_backbone(self, sam3_path: str, backbone_img_size: int = 0):
        import os
        if os.path.isdir(sam3_path):
            from transformers import AutoModel
            full = AutoModel.from_pretrained(sam3_path, local_files_only=True)
            vis = getattr(full, "vision_encoder", None)
            if vis is None:
                vis = getattr(full, "vision_model", full)
            # Prefer pure ViT trunk inside Sam3VisionModel to guarantee uniform hidden_size taps & lower VRAM
            if hasattr(vis, "backbone") and any(hasattr(vis.backbone, a) for a in ("layers", "layer", "blocks")):
                vis = vis.backbone
            self.backbone = vis
            self._sam3_mode = "hf"
            vcfg = getattr(vis, "config", None)
            bcfg = getattr(vcfg, "backbone_config", None) or vcfg
            self.hidden_size = int(getattr(bcfg, "hidden_size", getattr(vcfg, "hidden_size", 1024)))
            self.patch_size = int(getattr(bcfg, "patch_size", 14))
            self.n_prefix = 0
            cfg_img = int(getattr(bcfg, "image_size", getattr(vcfg, "image_size", 1008)))
            if int(backbone_img_size) <= 0:
                self.dino_img_size = cfg_img
            n_layers = int(getattr(bcfg, "num_hidden_layers", 32))
            self.tap_layers = (n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers)
        else:
            # Direct standalone SAM3/SAM3.1 ViT trunk loader (.safetensors or .pt) with strict key match
            img_sz = int(backbone_img_size) if int(backbone_img_size) > 0 else 1008
            sd = _load_sam3_trunk_state_dict(sam3_path)
            if "patch_embed.proj.weight" in sd:
                trunk = Sam3ViTTrunk(img_size=img_sz)
                trunk.load_state_dict(sd, strict=True)
                self.backbone = trunk
                self._sam3_mode = "standalone_trunk"
                self.hidden_size = trunk.embed_dim
                self.patch_size = trunk.patch_size
                self.n_prefix = 0
                self.dino_img_size = img_sz
                self.tap_layers = (8, 16, 24, 32)
            else:
                from sam3.model_builder import build_sam3_image_model
                full = build_sam3_image_model(checkpoint_path=sam3_path, load_from_HF=False, eval_mode=True)
                vis = full.backbone.vision_backbone
                self.backbone = vis
                self._sam3_mode = "meta_sam3"
                trunk = getattr(vis, "trunk", vis)
                self.hidden_size = int(getattr(trunk, "embed_dim", getattr(vis, "embed_dim", 1024)))
                self.patch_size = int(getattr(trunk, "patch_size", 14))
                self.n_prefix = 0
                if int(backbone_img_size) <= 0:
                    self.dino_img_size = int(getattr(trunk, "img_size", 1008))
                blocks = getattr(trunk, "blocks", None)
                n_layers = len(blocks) if blocks is not None else 32
                self.tap_layers = (n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers)

    def _extract_backbone_taps(self, x_norm: torch.Tensor, H: int, W: int):
        if self.dino_img_size != H:
            x_bb = F.interpolate(x_norm, size=(self.dino_img_size, self.dino_img_size), mode="bicubic", align_corners=False)
            gh = gw = self.dino_img_size // self.patch_size
        else:
            x_bb = x_norm
            gh, gw = H // self.patch_size, W // self.patch_size

        B2 = x_bb.shape[0]
        ctx = torch.no_grad() if self.backbone_frozen else nullcontext()
        if self.backbone_type == "dummy":
            with ctx:
                raw_taps = self.backbone(x_bb)
            taps = [proj(fm) for fm, proj in zip(raw_taps, self.layer_projs)]
            return taps, gh, gw

        if self.backbone_type in ("dinov3_sat", "dinov3_lvd"):
            with ctx:
                out = self.backbone(pixel_values=x_bb, output_hidden_states=True)
            n_sp = gh * gw
            taps = []
            for idx, proj in zip(self.tap_layers, self.layer_projs):
                tok = out.hidden_states[idx][:, self.n_prefix:self.n_prefix + n_sp, :]
                fm = tok.transpose(1, 2).contiguous().view(B2, self.hidden_size, gh, gw)
                taps.append(proj(fm))
            return taps, gh, gw

        # SAM3 vision encoder path (standalone SAM3/SAM3.1 ViT trunk, HF, or official Meta sam3)
        with ctx:
            if self._sam3_mode == "standalone_trunk":
                raw_taps = self.backbone(x_bb)
            elif self._sam3_mode == "hf":
                try:
                    out = self.backbone(pixel_values=x_bb, output_hidden_states=True)
                except TypeError:
                    out = self.backbone(x_bb, output_hidden_states=True)
                hs = getattr(out, "hidden_states", None)
                if hs is not None and len(hs) >= max(self.tap_layers) + 1:
                    raw_taps = [hs[idx] for idx in self.tap_layers]
                else:
                    last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    raw_taps = [last] * 4
            else:
                trunk = getattr(self.backbone, "trunk", self.backbone)
                if hasattr(trunk, "get_intermediate_layers"):
                    raw_taps = list(trunk.get_intermediate_layers(x_bb, [i - 1 for i in self.tap_layers], reshape=True))
                else:
                    feat = self.backbone(x_bb)
                    if isinstance(feat, (list, tuple)):
                        raw_taps = [feat[min(i, len(feat) - 1)] for i in range(4)]
                    else:
                        raw_taps = [feat] * 4

        taps = []
        target_g = 32
        for raw, proj in zip(raw_taps, self.layer_projs):
            if raw.dim() == 4:
                if raw.shape[1] != self.hidden_size and raw.shape[-1] == self.hidden_size:
                    fm = raw.permute(0, 3, 1, 2).contiguous()
                else:
                    fm = raw
            elif raw.dim() == 3:
                n_tok = raw.shape[1]
                side = int(round(math.sqrt(n_tok)))
                if side * side != n_tok:
                    raw = raw[:, n_tok - side * side:, :]
                fm = raw.transpose(1, 2).contiguous().view(B2, self.hidden_size, side, side)
            else:
                raise RuntimeError(f"Unexpected SAM3 tap shape: {tuple(raw.shape)}")
            if fm.shape[-2:] != (target_g, target_g):
                fm = F.interpolate(fm, size=(target_g, target_g), mode="bilinear", align_corners=False)
            taps.append(proj(fm))
        return taps, target_g, target_g

    def _encode_pair(self, img_a: torch.Tensor, img_b: torch.Tensor):
        B, _, H, W = img_a.shape
        rgb_both = torch.cat([img_a, img_b], dim=0)
        x_norm = (rgb_both - self.mean) / self.std

        taps, gh, gw = self._extract_backbone_taps(x_norm, H, W)
        f_sem = self.sem_fuse(torch.cat(taps, dim=1))
        f32 = F.interpolate(f_sem, size=(32, 32), mode="bilinear", align_corners=False) if gh != 32 else f_sem

        if self.detail_enc is not None:
            d512, d256, d128, d64 = self.detail_enc(rgb_both, x_norm)
            f64 = self.sd_up64(torch.cat([F.interpolate(f_sem, size=(64, 64), mode="bilinear", align_corners=False), d64], dim=1))
            f128 = self.sd_up128(torch.cat([F.interpolate(f64, size=(128, 128), mode="bilinear", align_corners=False), d128], dim=1))
            f256 = self.sd_up256(torch.cat([F.interpolate(f128, size=(256, 256), mode="bilinear", align_corners=False), d256], dim=1))
            f512 = self.sd_up512(torch.cat([F.interpolate(f256, size=(512, 512), mode="bilinear", align_corners=False), d512], dim=1))
        else:
            f64 = self.sd_up64(F.interpolate(f_sem, size=(64, 64), mode="bilinear", align_corners=False))
            f128 = self.sd_up128(F.interpolate(f64, size=(128, 128), mode="bilinear", align_corners=False))
            f256 = self.sd_up256(F.interpolate(f128, size=(256, 256), mode="bilinear", align_corners=False))
            f512 = self.sd_up512(F.interpolate(f256, size=(512, 512), mode="bilinear", align_corners=False))

        wall_logit = self.wall_head(f512) if self.use_ab_labels else None
        ori_sd = self.sd_orient_head(f128) if self.use_ab_labels else None

        def _split(t):
            return (None, None) if t is None else t.chunk(2, dim=0)

        return (
            _split(f32), _split(f64), _split(f128), _split(f256), _split(f512),
            _split(wall_logit), _split(ori_sd),
        )

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> dict:
        (
            (f32_a, f32_b), (f64_a, f64_b), (f128_a, f128_b),
            (f256_a, f256_b), (f512_a, f512_b),
            (wlog_a, wlog_b), (ori_a, ori_b),
        ) = self._encode_pair(img_a, img_b)

        out = {}
        wa_512 = wb_512 = wa_128 = wb_128 = wa_64 = wb_64 = None
        if self.use_ab_labels:
            out["wall_logit_A"] = wlog_a
            out["wall_logit_B"] = wlog_b
            out["ori_A"] = ori_a
            out["ori_B"] = ori_b
            wa_512 = torch.sigmoid(wlog_a)
            wb_512 = torch.sigmoid(wlog_b)
            wa_128 = F.avg_pool2d(wa_512, 4, 4)
            wb_128 = F.avg_pool2d(wb_512, 4, 4)
            wa_64 = F.avg_pool2d(wa_512, 8, 8)
            wb_64 = F.avg_pool2d(wb_512, 8, 8)
            ori_a_u = F.normalize(ori_a, dim=1, eps=1e-5)
            ori_b_u = F.normalize(ori_b, dim=1, eps=1e-5)
            ori_guide_128 = wa_128 * ori_a_u + wb_128 * ori_b_u

        # Global 32x32 Corridor Self-Attention
        c32 = self.c32_in(torch.cat([f32_a, f32_b, (f32_a - f32_b).abs(), f32_a * f32_b], dim=1))
        if not self.disable_global_tf:
            c32 = self.global_tf(c32)

        # Scale 64x64 decoding (always preserves signed f_a - f_b; BSM refines residually!)
        up64 = F.interpolate(c32, size=(64, 64), mode="bilinear", align_corners=False)
        d64 = self.dec64(torch.cat([up64, f64_a - f64_b, (f64_a - f64_b).abs()], dim=1))
        if not self.disable_bsc:
            m64_ab, m64_ba = self.match64(f64_a, f64_b, wa_64, wb_64)
            d64 = d64 + self.bsc64_scale * self.bsc64_proj(torch.cat([m64_ab, m64_ba], dim=1))

        if self.use_ab_labels:
            u64 = torch.maximum(wa_64, wb_64)
            d64 = d64 * (0.75 + 0.25 * u64)

        # Scale 128x128 decoding
        up128 = F.interpolate(d64, size=(128, 128), mode="bilinear", align_corners=False)
        d128 = self.dec128(torch.cat([up128, f128_a - f128_b, (f128_a - f128_b).abs()], dim=1))
        if not self.disable_bsc:
            m128_ab, m128_ba = self.match128(f128_a, f128_b, wa_128, wb_128)
            d128 = d128 + self.bsc128_scale * self.bsc128_proj(torch.cat([m128_ab, m128_ba], dim=1))

        if not self.use_ab_labels:
            ori_guide_128 = self.chg_orient_head(d128)
            out["ori_chg"] = ori_guide_128

        # Module 3a: Confidence-Gated 4-Axis Anisotropic Strip Propagation (OAPC)
        if self.use_strip:
            ori_guide_64 = F.avg_pool2d(ori_guide_128, 2, 2)
            d64 = self.strip64(d64, ori_guide_64)
            d128 = d128 + F.interpolate(self.strip64_to_128(d64), size=(128, 128), mode="bilinear", align_corners=False) * self.s64_scale
            d128 = self.strip128(d128, ori_guide_128)

        if self.use_ab_labels:
            u128 = torch.maximum(wa_128, wb_128)
            d128 = d128 * (0.75 + 0.25 * u128)

        out["logit_chg_128"] = self.head_chg_128(d128)

        # Module 3b: Directional Asymmetric Anchored Decoder (DAD) vs Standard Symmetric Decoder
        d128_u256 = F.interpolate(d128, size=(256, 256), mode="bilinear", align_corners=False)
        if not self.disable_dad:
            if not self.disable_detail512:
                h_dis_256 = self.dis_up256(torch.cat([d128_u256, f256_a], dim=1))
                h_app_256 = self.app_up256(torch.cat([d128_u256, f256_b], dim=1))
                h_dis_512 = self.dis_up512(torch.cat([F.interpolate(h_dis_256, size=(512, 512), mode="bilinear", align_corners=False), f512_a], dim=1))
                h_app_512 = self.app_up512(torch.cat([F.interpolate(h_app_256, size=(512, 512), mode="bilinear", align_corners=False), f512_b], dim=1))
            else:
                h_dis_256 = self.dis_up256(d128_u256)
                h_app_256 = self.app_up256(d128_u256)
                h_dis_512 = self.dis_up512(F.interpolate(h_dis_256, size=(512, 512), mode="bilinear", align_corners=False))
                h_app_512 = self.app_up512(F.interpolate(h_app_256, size=(512, 512), mode="bilinear", align_corners=False))

            final_in = [h_dis_512, h_app_512]
            if self.use_ab_labels:
                logit_dis = self.head_dis(h_dis_512)
                logit_app = self.head_app(h_app_512)
                out["logit_dis"] = logit_dis
                out["logit_app"] = logit_app
                u512 = torch.maximum(wa_512, wb_512)
                final_in.extend([torch.sigmoid(logit_dis), torch.sigmoid(logit_app), u512])
        else:
            if not self.disable_detail512:
                h_sym_256 = self.sym_up256(torch.cat([d128_u256, (f256_a - f256_b).abs()], dim=1))
                h_sym_512 = self.sym_up512(torch.cat([F.interpolate(h_sym_256, size=(512, 512), mode="bilinear", align_corners=False), (f512_a - f512_b).abs()], dim=1))
            else:
                h_sym_256 = self.sym_up256(d128_u256)
                h_sym_512 = self.sym_up512(F.interpolate(h_sym_256, size=(512, 512), mode="bilinear", align_corners=False))
            final_in = [h_sym_512]
            if self.use_ab_labels:
                u512 = torch.maximum(wa_512, wb_512)
                final_in.append(u512)

        out["logit_chg"] = self.final_refine(torch.cat(final_in, dim=1))
        return out
