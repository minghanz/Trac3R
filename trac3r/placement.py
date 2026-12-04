"""Place the generated shape in the camera frame.

The first P latent tokens are pinned to the P observed anchors. The VAE reads
each pinned token's object-frame position q_i; the anchor c_i is in the camera
frame. A closed-form similarity c ~ s R q + t (Umeyama) gives the pose.
"""
from __future__ import annotations

import torch


def fit_sim3(q: torch.Tensor, c: torch.Tensor, eps: float = 1e-8):
    """Umeyama fit, in float64. q, c: [B, P, 3]. Returns R [B,3,3], t [B,3], s [B]
    with c ~ s R q + t, in the dtype of q."""
    dtype, n = q.dtype, q.shape[-2]
    src, dst = q.double(), c.double()
    w = torch.full(src.shape[:-1], 1.0 / n, dtype=src.dtype, device=src.device)
    w_col = w.unsqueeze(-1)
    mu_src = (w_col * src).sum(dim=-2)
    mu_dst = (w_col * dst).sum(dim=-2)
    src_c = src - mu_src.unsqueeze(-2)
    dst_c = dst - mu_dst.unsqueeze(-2)
    var_src = (w * src_c.pow(2).sum(dim=-1)).sum(dim=-1).clamp_min(eps)
    sigma = torch.einsum("...ni,...nj->...ij", w_col * dst_c, src_c)
    U, D, Vt = torch.linalg.svd(sigma)
    sign = torch.sign(torch.linalg.det(U) * torch.linalg.det(Vt))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    S = torch.eye(3, dtype=src.dtype, device=src.device).expand(*sigma.shape[:-2], 3, 3).clone()
    S[..., 2, 2] = sign
    R = U @ S @ Vt
    s = (D * torch.diagonal(S, dim1=-2, dim2=-1)).sum(dim=-1) / var_src
    t = mu_dst - s.unsqueeze(-1) * torch.einsum("...ij,...j->...i", R, mu_src)
    return R.to(dtype), t.to(dtype), s.to(dtype)
