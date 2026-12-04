"""Build the model and load the released weights.

The weights file holds the denoiser (`model.*`, fp32) and the shape VAE
(`first_stage_model.*`, fp16). The image encoder is DINOv2-large at a pinned
commit, with its weights rounded to fp16 and run in fp32.
"""
from __future__ import annotations

import os

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from hy3dshape.models.partial_cloud_encoder import encode_partial_cloud
from hy3dshape.utils.misc import instantiate_from_config

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "trac3r.yaml")


class Trac3RModel(torch.nn.Module):
    """`model`: the anchored DiT; `first_stage_model`: the shape VAE;
    `cond_stage_model`: the image encoder."""

    def __init__(self, cfg):
        super().__init__()
        self.model = instantiate_from_config(cfg.denoiser)
        self.cond_stage_model = instantiate_from_config(cfg.image_encoder)
        self.first_stage_model = instantiate_from_config(cfg.vae)
        self.z_scale_factor = float(cfg.z_scale_factor)
        self.first_stage_model.half()
        self.cond_stage_model.half().float()
        self.model.float()

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode_conditioning(self, cond_points, cond_normals, anchor_points, anchor_normals):
        """Partial cloud -> [B, P, 64] condition tokens, one per anchor."""
        out = encode_partial_cloud(
            self.first_stage_model, points=cond_points, normals=cond_normals,
            anchor_points=anchor_points, anchor_normals=anchor_normals,
            center=True, sample_posterior=False, return_positions=False)
        return out["z"]


def _dinov2_snapshot(repo_id: str, revision: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, revision=revision,
                             allow_patterns=["config.json", "*.safetensors", "*.json"])


def load_model(weights: str | None = None, config: str = DEFAULT_CONFIG,
               device: str = "cuda") -> tuple[Trac3RModel, "OmegaConf"]:
    """Build the model, load the release weights, return (model, config).

    weights: a local .safetensors path, or None to download it from the
    Hugging Face repo named in the config.
    """
    cfg = OmegaConf.load(config)
    enc = cfg.model.image_encoder.params.main_image_encoder.kwargs
    enc.version = _dinov2_snapshot(cfg.weights.dinov2_repo, cfg.weights.dinov2_revision)
    model = Trac3RModel(cfg.model)

    if weights is None:
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(cfg.weights.repo, cfg.weights.filename,
                                  revision=cfg.weights.get("revision"))
    sd = load_file(weights, device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in {weights}: {unexpected[:8]}")
    # The encoder is not in the file; every other key must be.
    bad = [k for k in missing if not k.startswith("cond_stage_model.")]
    if bad:
        raise RuntimeError(f"missing keys in {weights}: {bad[:8]} ({len(bad)} total)")
    return model.to(device).eval(), cfg
