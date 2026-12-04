"""Flow-matching sampler with classifier-free guidance over image + partial cloud.

Linear path x_t = t * data + (1 - t) * noise with velocity prediction; Euler steps
from t = 0 (noise) to t = 1 (data). The unconditional branch drops both the image
and the cloud.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def sample_latents(model, batch: dict, *, num_steps: int = 50, guidance_scale: float = 5.0,
                   seed: int = 0) -> torch.Tensor:
    """batch: image [B,3,H,W] in [-1,1], mask [B,1,H,W] in [0,1], cond_points,
    cond_normals [B,N,3], anchor_points_cam, anchor_normals_cam [B,P,3], anchor_uv [B,P,2].
    Returns latents [B, 512, 64] (fp32), in the space `decode_latents` takes."""
    dev = model.device
    img = batch["image"].to(dev)
    msk = batch["mask"].to(dev)
    B = img.shape[0]

    enc = model.cond_stage_model
    cond_ctx = enc(image=img, mask=msk)
    un_ctx = enc.unconditional_embedding(B)

    pc = model.z_scale_factor * model.encode_conditioning(
        batch["cond_points"].to(dev), batch["cond_normals"].to(dev),
        batch["anchor_points_cam"].to(dev), batch["anchor_normals_cam"].to(dev))

    ctx = {k: torch.cat([cond_ctx[k], un_ctx[k]], dim=0) for k in cond_ctx}
    ctx["pc"] = torch.cat([pc, pc], dim=0)
    uv = batch["anchor_uv"].to(dev)
    ctx["anchor_uv"] = torch.cat([uv, uv], dim=0)
    ctx["pc_keep"] = torch.cat([torch.ones(B, device=dev), torch.zeros(B, device=dev)])

    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(B, *model.first_stage_model.latent_shape, generator=g).to(dev)
    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=dev)
    for i in range(num_steps):
        t = ts[i].expand(2 * B)
        v = model.model(torch.cat([x, x], dim=0), t, ctx)
        v_c, v_u = v.chunk(2)
        v = v_u + guidance_scale * (v_c - v_u)
        x = x + v.float() * (ts[i + 1] - ts[i])
    return x.float()


@torch.no_grad()
def decode_latents(model, latents: torch.Tensor) -> torch.Tensor:
    """Latents -> decoded VAE features (input of `latents2mesh` and `predict_offsets`)."""
    vae = model.first_stage_model
    return vae(latents / vae.scale_factor)
