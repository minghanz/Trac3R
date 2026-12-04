"""Trac3R denoiser: the Hunyuan3D-2.1 DiT conditioned on an image and on a
partial point cloud given as P anchor tokens.

Conditioning (`contexts` passed to `forward`):
    main       [B, 257, context_dim]  DINOv2 image tokens (CLS first, then 16x16 patches);
                                      all zeros = no image (the unconditional branch)
    pc         [B, P, cond_pc_dim]    partial-cloud tokens, one per anchor
    pc_keep    [B]                    1 = use the cloud, 0 = replace it by learned null tokens
    anchor_uv  [B, P, 2]              anchor pixel positions in [0, 1] (u = x / width); NaN = none

The cloud reaches the network in two ways:
1. Context: the anchor tokens are projected to `context_dim`, tagged with a
   modality embedding and appended to the image tokens, so every cross-attention
   layer attends over image and cloud tokens together. A learned per-layer logit
   bias (`pc_gate`) is added on the cloud keys.
2. Slots: latent slot i < P is the shape token of anchor i. It gets anchor token i
   (through `anchor_proj`) and an anchor role embedding added to its input; the
   other slots get the non-anchor role embedding.
Each anchor also gets the DINOv2 patch feature at its pixel, added in both places.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hunyuandit import FinalLayer, HunYuanDiTBlock, RMSNorm_zero_center, TimestepEmbedder


class HunYuanDiTPlainAnchored(nn.Module):
    def __init__(
        self,
        *,
        input_size: int = 512,
        in_channels: int = 64,
        hidden_size: int = 1536,
        context_dim: int = 1024,
        depth: int = 21,
        num_heads: int = 16,
        qk_norm: bool = True,
        qkv_bias: bool = False,
        text_len: int = 257,
        cond_pc_dim: int = 64,
        num_anchor_slots: int = 128,
        pix_feat_dim: int = 1024,
    ):
        super().__init__()

        self.input_size = input_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.hidden_size = hidden_size
        self.context_dim = context_dim
        self.depth = depth
        self.num_heads = num_heads
        self.text_len = text_len
        self.cond_pc_dim = cond_pc_dim
        self.num_anchor_slots = num_anchor_slots

        self.x_embedder = nn.Linear(in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size, hidden_size * 4)
        self.blocks = nn.ModuleList([
            HunYuanDiTBlock(hidden_size=hidden_size,
                            num_heads=num_heads,
                            text_states_dim=context_dim,
                            qk_norm=qk_norm,
                            norm_layer=nn.LayerNorm,
                            qk_norm_layer=RMSNorm_zero_center,
                            qkv_bias=qkv_bias,
                            skip_connection=layer > depth // 2)
            for layer in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, self.out_channels)

        # DINOv2 patch feature at each anchor's pixel -> slot (anchor_pix_proj) and
        # context token (ctx_pix_proj). Output Linears are zero-initialized.
        self.anchor_pix_proj = nn.Sequential(nn.LayerNorm(pix_feat_dim),
                                             nn.Linear(pix_feat_dim, hidden_size))
        self.ctx_pix_proj = nn.Sequential(nn.LayerNorm(pix_feat_dim),
                                          nn.Linear(pix_feat_dim, context_dim))
        for m in (self.anchor_pix_proj[1], self.ctx_pix_proj[1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

        # Anchor token -> context token.
        self.pc_context_proj = nn.Sequential(
            nn.Linear(cond_pc_dim, context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, context_dim),
        )
        nn.init.zeros_(self.pc_context_proj[2].weight)
        nn.init.zeros_(self.pc_context_proj[2].bias)

        # Modality embedding: row 0 is added to image tokens, row 1 to cloud tokens.
        self.modality_embed = nn.Parameter(torch.zeros(2, context_dim))
        # Per-layer cross-attention logit bias on the cloud tokens.
        self.pc_gate = nn.Parameter(torch.full((depth,), -6.0))
        # Anchor tokens used when pc_keep = 0.
        self.null_pc_token = nn.Parameter(torch.zeros(1, 1, cond_pc_dim))

        # Anchor token -> its slot, and the slot role embedding (0 = other, 1 = anchor).
        self.anchor_proj = nn.Linear(cond_pc_dim, hidden_size)
        nn.init.zeros_(self.anchor_proj.weight)
        nn.init.zeros_(self.anchor_proj.bias)
        self.slot_role = nn.Embedding(2, hidden_size)
        nn.init.zeros_(self.slot_role.weight)

    @staticmethod
    def _anchor_pixel_feats(img_tokens, uv):
        """Bilinear sample of the patch-token grid at each anchor: [B, N, C], [B, P, 2] -> [B, P, C].

        `img_tokens` holds g*g patch tokens, optionally after a CLS token. Anchors
        with a non-finite uv get a zero feature.
        """
        B, N, C = img_tokens.shape
        g = int(round(math.sqrt(N)))
        if g * g != N:
            g = int(round(math.sqrt(N - 1)))
            assert g * g == N - 1, f"image context of {N} tokens is not a square patch grid"
            img_tokens = img_tokens[:, 1:]
        grid = img_tokens.transpose(1, 2).reshape(B, C, g, g).float()
        uv = uv.to(grid.device).float()
        bad = ~torch.isfinite(uv).all(-1)                                   # [B, P]
        xy = torch.where(bad[..., None], torch.zeros_like(uv), uv) * 2.0 - 1.0
        f = F.grid_sample(grid, xy[:, :, None, :], mode="bilinear",
                          padding_mode="zeros", align_corners=False)        # [B, C, P, 1]
        f = f[..., 0].transpose(1, 2)                                       # [B, P, C]
        f = f.masked_fill(bad[..., None], 0.0)
        return f

    def forward(self, x, t, contexts):
        """x [B, L, in_channels] noisy latents, t [B] flow time -> velocity [B, L, in_channels]."""
        cond = contexts['main']
        pc = contexts['pc']
        pc_keep = contexts['pc_keep']

        pix = self._anchor_pixel_feats(cond, contexts['anchor_uv']).to(x.dtype)
        # 0 for an item without image (all-zero tokens): its pixel terms are dropped.
        pix_on = (cond.abs().amax(dim=(1, 2)) > 0).to(x.dtype).view(-1, 1, 1)

        c = self.t_embedder(t)
        x = self.x_embedder(x)

        B, P, _ = pc.shape
        assert P == self.num_anchor_slots, (
            f"got {P} anchor tokens but num_anchor_slots={self.num_anchor_slots}")
        pc = pc.to(x.dtype)
        keep = pc_keep.to(x.dtype).view(B, 1, 1)
        pc = keep * pc + (1.0 - keep) * self.null_pc_token.to(x.dtype)

        # (1) context: image tokens followed by the anchor tokens
        n_img = cond.shape[1]
        pc_ctx = self.pc_context_proj(pc) + self.modality_embed[1].to(x.dtype)
        pc_ctx = pc_ctx + keep * pix_on * self.ctx_pix_proj(pix)
        cond = torch.cat([cond + self.modality_embed[0].to(cond.dtype), pc_ctx], dim=1)

        # (2) slots: role embedding on every slot, anchor token i on slot i < P
        role = self.slot_role.weight.to(x.dtype)
        add = role[0][None, None, :].expand(B, x.shape[1], -1).clone()
        add[:, :P] = role[1][None, None, :] + self.anchor_proj(pc)
        add[:, :P] = add[:, :P] + pix_on * self.anchor_pix_proj(pix)
        x = x + keep * add

        x = torch.cat([c, x], dim=1)   # timestep token first

        skip_value_list = []
        for layer, block in enumerate(self.blocks):
            skip_value = None if layer <= self.depth // 2 else skip_value_list.pop()
            x = block(x, cond, skip_value=skip_value,
                      attn_bias=self._pc_attn_bias(layer, n_img, P, x.dtype, x.device))
            if layer < self.depth // 2:
                skip_value_list.append(x)

        return self.final_layer(x)

    def _pc_attn_bias(self, layer: int, n_img: int, n_pc: int, dtype, device):
        """[1, 1, 1, n_img + n_pc] logit bias: 0 on image keys, pc_gate[layer] on cloud keys."""
        img = torch.zeros(n_img, dtype=dtype, device=device)
        pc = self.pc_gate[layer].to(dtype=dtype, device=device).expand(n_pc)
        return torch.cat([img, pc]).view(1, 1, 1, n_img + n_pc)
