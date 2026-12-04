"""Observations -> meshes placed in the camera frame."""
from __future__ import annotations

import gc
from dataclasses import dataclass

import numpy as np
import torch

from .observation import Observation, to_batch
from .placement import fit_sim3
from .sampler import decode_latents, sample_latents

GL_TO_CV = np.diag([1.0, -1.0, -1.0])     # OpenGL camera axes -> OpenCV (x right, y down, z forward)


@dataclass
class Prediction:
    vertices_obj: np.ndarray     # [V, 3] object frame (as generated, longest side ~2)
    faces: np.ndarray            # [F, 3]
    sim3: dict                   # R, t, s: object frame -> normalized camera frame (OpenGL)
    anchor_residual: float       # mean |s R q + t - c| over anchors, normalized units
    obs: Observation

    def vertices_camera(self, opencv: bool = True) -> np.ndarray:
        """Vertices in meters in the input camera's frame."""
        R, t, s = (np.asarray(self.sim3[k], np.float64) for k in ("R", "t", "s"))
        v = self.obs.to_metric(s * self.vertices_obj @ R.T + t)
        return v @ GL_TO_CV.T if opencv else v

    def export(self, path_camera: str, path_object: str | None = None):
        import trimesh
        trimesh.Trimesh(self.vertices_camera(), self.faces).export(path_camera)
        if path_object:
            trimesh.Trimesh(self.vertices_obj, self.faces).export(path_object)


@torch.no_grad()
def predict(model, cfg, observations: list[Observation]) -> list[Prediction | None]:
    """Run one batch of observations. Returns one
    Prediction per observation, None where marching cubes fails."""
    inf = cfg.inference
    batch = to_batch(observations)
    vae = model.first_stage_model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lat = sample_latents(model, batch, num_steps=inf.num_steps,
                             guidance_scale=inf.guidance_scale, seed=inf.seed)
        feats = decode_latents(model, lat)
    P = batch["anchor_points_cam"].shape[1]
    q = vae.predict_offsets(feats.to(next(vae.parameters()).dtype))[:, :P].float()
    c = batch["anchor_points_cam"].to(q.device)
    R, t, s = fit_sim3(q, c)

    out = []
    for i, o in enumerate(observations):
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m = vae.latents2mesh(feats[i:i + 1], bounds=inf.box_v, mc_level=inf.mc_level,
                                     num_chunks=20000, octree_resolution=inf.octree_resolution,
                                     mc_algo="mc", enable_pbar=False)
            m = m[0] if isinstance(m, list) else m
            assert m is not None and len(m.mesh_v) > 0
        except Exception:
            out.append(None)
            continue
        V, F = np.asarray(m.mesh_v), np.asarray(m.mesh_f)
        sim3 = dict(R=R[i].cpu().numpy(), t=t[i].cpu().numpy(), s=float(s[i]))
        fit = float(s[i]) * (q[i].float() @ R[i].float().T) + t[i].float()
        resid = float((fit - c[i].float()).norm(dim=-1).mean())
        out.append(Prediction(V, F, sim3, resid, o))
    del feats, lat
    gc.collect()
    torch.cuda.empty_cache()
    return out
