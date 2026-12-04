"""Encode a partial point cloud into latent tokens with the shape VAE's encoder.

Each anchor point becomes one token: the anchor queries cross-attend to the
whole cloud, then pass the encoder's self-attention layers, exactly as surface
points do in the VAE. The cloud is centered on its own centroid first. Inputs are
points with unit normals; the sharp-edge feature channel of the VAE is 0.
"""

from __future__ import annotations

import torch


def _point_features(normals: torch.Tensor, point_feats: int) -> torch.Tensor:
    """[B, N, 3] normals -> [B, N, point_feats] encoder features (normal, sharp-edge flag 0)."""
    if point_feats == 3:
        return normals
    if point_feats == 4:
        return torch.cat([normals, torch.zeros_like(normals[..., :1])], dim=-1)
    raise ValueError(f"point_feats must be 3 or 4, got {point_feats}")


@torch.no_grad()
def encode_partial_cloud(
    vae,
    points: torch.Tensor,
    normals: torch.Tensor,
    anchor_points: torch.Tensor,
    anchor_normals: torch.Tensor,
    center: bool = True,
    sample_posterior: bool = False,
    return_positions: bool = False,
) -> dict:
    """Partial cloud -> one latent token per anchor.

    Args:
        points, normals: [B, N, 3] the observed cloud.
        anchor_points, anchor_normals: [B, P, 3] the anchors, in the frame of `points`.
        center: subtract the cloud's centroid from points and anchors.
        sample_posterior: must be False (the posterior mean is returned).
        return_positions: also return the position head's estimate for each token.

    Returns dict:
        z              [B, P, embed_dim] latent tokens (posterior mean)
        anchor_points  [B, P, 3] the anchors as given
        centroid       [B, 1, 3] what was subtracted (zeros if center=False)
        pred_positions [B, P, 3] (if return_positions) object-frame positions
    """
    if sample_posterior:
        raise ValueError("only the posterior mean is supported (sample_posterior=False)")
    B = points.shape[0]
    encoder = vae.encoder

    if center:
        centroid = points.mean(dim=1, keepdim=True)
    else:
        centroid = torch.zeros(B, 1, 3, device=points.device, dtype=points.dtype)

    data_pc = points - centroid
    query_pc = anchor_points - centroid

    data_feats = _point_features(normals, encoder.point_feats)
    query_feats = _point_features(anchor_normals, encoder.point_feats)

    query_in = torch.cat([encoder.fourier_embedder(query_pc), query_feats], dim=-1)
    data_in = torch.cat([encoder.fourier_embedder(data_pc), data_feats], dim=-1)

    latents = encoder.cross_attn(encoder.input_proj(query_in), encoder.input_proj(data_in))
    if encoder.self_attn is not None:
        latents = encoder.self_attn(latents)
    if encoder.ln_post is not None:
        latents = encoder.ln_post(latents)

    # pre_kl gives [mean, logvar]; the token is the mean.
    z, _ = torch.chunk(vae.pre_kl(latents), 2, dim=-1)

    out = {"z": z, "anchor_points": anchor_points, "centroid": centroid}
    if return_positions:
        out["pred_positions"] = vae.predict_offsets(vae(z))
    return out
