# Modified by the Trac3R authors (2026) from the Tencent Hunyuan3D-2.1 file models/autoencoders/model.py. See LICENSE and Notice.txt.
# Open Source Model Licensed under the Apache License Version 2.0
# and Other Licenses of the Third-Party Components therein:
# The below Model in this distribution may have been modified by THL A29 Limited
# ("Tencent Modifications"). All Tencent Modifications are Copyright (C) 2024 THL A29 Limited.

# Copyright (C) 2024 THL A29 Limited, a Tencent company.  All rights reserved.
# The below software and/or models in this distribution may have been
# modified by THL A29 Limited ("Tencent Modifications").
# All Tencent Modifications are Copyright (C) THL A29 Limited.

# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

"""Shape VAE (Hunyuan3D-2.1 ShapeVAE) with a per-token position head."""

import torch
import torch.nn as nn

from .attention_blocks import FourierEmbedder, Transformer, CrossAttentionDecoder, PointCrossAttentionEncoder
from .surface_extractors import MCSurfaceExtractor
from .volume_decoders import HierarchicalVolumeDecoding


class ShapeVAE(nn.Module):
    """Latents [B, T, embed_dim] -> `forward` -> decoded tokens [B, T, width].

    The decoded tokens feed the occupancy decoder (`geo_decoder`, through
    `latents2mesh`) and the position head (`predict_offsets`). The point encoder
    (`encoder`, `pre_kl`) is run by `encode_partial_cloud`.
    """

    def __init__(
        self,
        *,
        num_latents: int,
        embed_dim: int,
        width: int,
        heads: int,
        num_decoder_layers: int,
        num_encoder_layers: int = 8,
        point_feats: int = 3,
        geo_decoder_mlp_expand_ratio: int = 4,
        geo_decoder_ln_post: bool = True,
        num_freqs: int = 8,
        include_pi: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        scale_factor: float = 1.0,
        use_ln_post: bool = True,
    ):
        super().__init__()
        self.volume_decoder = HierarchicalVolumeDecoding()
        self.surface_extractor = MCSurfaceExtractor()

        self.fourier_embedder = FourierEmbedder(num_freqs=num_freqs, include_pi=include_pi)

        self.encoder = PointCrossAttentionEncoder(
            fourier_embedder=self.fourier_embedder,
            point_feats=point_feats,
            width=width,
            heads=heads,
            layers=num_encoder_layers,
            qkv_bias=qkv_bias,
            use_ln_post=use_ln_post,
            qk_norm=qk_norm
        )

        self.pre_kl = nn.Linear(width, embed_dim * 2)
        self.post_kl = nn.Linear(embed_dim, width)

        self.transformer = Transformer(
            width=width,
            layers=num_decoder_layers,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )

        # Position head: decoded token -> its point's position in the object frame.
        self.coord_predictor = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, 3)
        )

        self.geo_decoder = CrossAttentionDecoder(
            fourier_embedder=self.fourier_embedder,
            out_channels=1,
            mlp_expand_ratio=geo_decoder_mlp_expand_ratio,
            enable_ln_post=geo_decoder_ln_post,
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )

        self.scale_factor = scale_factor
        self.latent_shape = (num_latents, embed_dim)

    def forward(self, latents):
        latents = self.post_kl(latents)
        latents = self.transformer(latents)
        return latents

    def predict_offsets(self, z: torch.Tensor) -> torch.Tensor:
        """Decoded tokens [B, T, width] -> positions [B, T, 3] in the object frame."""
        return self.coord_predictor(z)

    def latents2mesh(self, latents: torch.FloatTensor, **kwargs):
        """Decoded tokens -> list of `Latent2MeshOutput` (None where extraction fails).

        `volume_decoder` evaluates the occupancy on a grid and `surface_extractor`
        meshes it; kwargs (bounds, octree_resolution, mc_level, num_chunks, ...)
        go to both.
        """
        grid_logits = self.volume_decoder(latents, self.geo_decoder, **kwargs)
        outputs = self.surface_extractor(grid_logits, **kwargs)
        return outputs
