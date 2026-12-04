"""One RGB-D view of an object -> the model's input.

Inputs: an RGB image, the object's visible mask, a metric depth map (meters, z
along the optical axis, same resolution as the mask) and the 3x3 intrinsics K.

  1. Screen the depth (`depth_screen`).
  2. Back-project it to the camera frame (OpenGL axes: x right, y up, z towards
     the viewer), estimate a normal per pixel from its grid neighbors, pick 128
     anchors by farthest-point sampling away from depth edges, and sample 4096
     condition points.
  3. Normalize: center the cloud's bounding box and scale its longest side to 1.96.
  4. Crop the image to a square around the object on a white background, 512 px.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .depth_screen import cluster_screen, sor_screen

IMAGE_SIZE = 512
FILL = 0.76                  # object size / crop size
NUM_ANCHORS = 128
COND_SIZE = 4096
NORM_HALF_EXTENT = 0.98


@dataclass
class Observation:
    image: np.ndarray            # [512, 512, 3] uint8, the conditioning image
    mask: np.ndarray             # [512, 512] uint8 0/255
    cond_points: np.ndarray      # [4096, 3] normalized camera frame
    cond_normals: np.ndarray     # [4096, 3]
    anchor_points_cam: np.ndarray    # [128, 3] normalized camera frame
    anchor_normals_cam: np.ndarray   # [128, 3]
    anchor_uv: np.ndarray        # [128, 2] position in `image`, in [0, 1]
    norm_s: float                # normalized = meters_gl * norm_s + norm_t
    norm_t: np.ndarray           # [3]
    screen_info: dict

    def to_metric(self, p: np.ndarray) -> np.ndarray:
        """Normalized camera frame -> meters, OpenGL camera axes."""
        return (np.asarray(p, np.float64) - self.norm_t) / self.norm_s


# ---------------------------------------------------------------------------- depth

def screen_depth(depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray, sor: bool = False):
    """Metric depth -> the screened map (+inf off the object) and what the screen did."""
    out = np.asarray(depth_m, np.float32).copy()
    out[~mask] = np.inf
    out[~np.isfinite(out)] = np.inf
    out[out <= 0] = np.inf
    info = {}
    K = np.asarray(K, np.float64)
    if sor:
        out, sinfo = sor_screen(out, mask, K)
        info.update(sinfo)
    out, cinfo = cluster_screen(out, mask & np.isfinite(out), K)
    info.update(cinfo)
    info["valid_px"] = int(np.isfinite(out).sum())
    return out, info


def _pointmap(depth: np.ndarray, K: np.ndarray):
    """Depth [H, W] -> camera-frame points [H, W, 3] (OpenGL axes) and validity."""
    H, W = depth.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
    rays = np.stack([(uu - cx) / fx, -(vv - cy) / fy, -np.ones_like(uu)], axis=-1)
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    pts = rays * np.where(valid, d, 0.0)[..., None]
    pts[~valid] = 0.0
    return pts.astype(np.float32), valid


def _normals(P: np.ndarray, valid: np.ndarray):
    """Normals from central differences on the pixel grid, facing the camera."""
    H, W, _ = P.shape
    P = P.astype(np.float64)
    du, dv = np.zeros_like(P), np.zeros_like(P)
    du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dv[1:-1, :] = P[2:, :] - P[:-2, :]
    ok = np.zeros((H, W), dtype=bool)
    ok[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2]
                      & valid[2:, 1:-1] & valid[:-2, 1:-1])
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    ok &= norm[..., 0] > 1e-12
    n = n / np.maximum(norm, 1e-12)
    n[np.sum(n * -P, axis=-1) < 0.0] *= -1.0
    n[~ok] = 0.0
    return n.astype(np.float32), ok


def _depth_edges(depth: np.ndarray, valid: np.ndarray, rel_tol=0.02, abs_tol=0.005):
    """Pixels next to an invalid pixel or a depth jump > max(abs_tol, rel_tol * depth)."""
    d = np.where(valid, np.asarray(depth, dtype=np.float64), np.nan)
    tol = np.maximum(abs_tol, rel_tol * np.nan_to_num(d, nan=0.0))
    edge = ~valid
    for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        nb = np.roll(d, shift, axis=axis)
        sl = [slice(None), slice(None)]
        sl[axis] = slice(0, 1) if shift > 0 else slice(-1, None)
        nb[tuple(sl)] = np.nan
        jump = np.abs(nb - d)
        edge |= ~np.isfinite(jump) | (jump > tol)
    return edge


def _fps(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point sampling from a random start; k indices."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    idx = np.empty(k, dtype=np.int64)
    idx[0] = rng.integers(len(pts))
    diff = pts - pts[idx[0]]
    d = np.einsum("ij,ij->i", diff, diff)
    for i in range(1, k):
        idx[i] = int(np.argmax(d))
        diff = pts - pts[idx[i]]
        np.minimum(d, np.einsum("ij,ij->i", diff, diff), out=d)
    return idx


def _partial_cloud(depth: np.ndarray, K: np.ndarray, rng: np.random.Generator):
    """Screened depth -> condition cloud, anchors and the anchors' pixels; None if too sparse."""
    P, valid = _pointmap(depth, K)
    N, n_ok = _normals(P, valid)
    keep = valid & n_ok
    anchor_ok = keep & ~_depth_edges(depth, valid)
    if keep.sum() < 64 or anchor_ok.sum() < NUM_ANCHORS:
        return None
    cloud, cloud_n = P[keep], N[keep]
    a = _fps(P[anchor_ok], NUM_ANCHORS, rng)
    sel = rng.choice(len(cloud), COND_SIZE, replace=len(cloud) < COND_SIZE)
    return dict(cond_points=cloud[sel], cond_normals=cloud_n[sel],
                anchor_points=P[anchor_ok][a], anchor_normals=N[anchor_ok][a],
                anchor_pix=np.stack(np.nonzero(anchor_ok), axis=1)[a])


# ---------------------------------------------------------------------------- image

def bbox_from_mask(mask: np.ndarray) -> list[int]:
    """[x, y, w, h] of the mask (w = xmax - xmin, as BOP's `bbox_visib`)."""
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())]


def crop_image(rgb, mask, bbox, fill: float | None, size: int = IMAGE_SIZE):
    """Square crop around the object, white outside the mask, size x size.

    fill: the mask's longest side as a fraction of the crop side (None: the bbox's
    longest side fills 0.7832 of it). Returns
    (image, mask, uv), where uv maps pixel (x, y) of `rgb` to [0, 1] crop coordinates.
    """
    x, y, w, h = bbox
    half = max(w, h) / 0.7832 / 2.0
    x0, y0, x1, y1 = (int(round(v)) for v in (x + w / 2.0 - half, y + h / 2.0 - half,
                                              x + w / 2.0 + half, y + h / 2.0 + half))
    H, W = mask.shape
    px0, py0, px1, py1 = max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)
    rgb_p = cv2.copyMakeBorder(rgb, py0, py1, px0, px1, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    msk_p = cv2.copyMakeBorder(mask.astype(np.uint8), py0, py1, px0, px1, cv2.BORDER_CONSTANT, value=0)
    xs, ys = x0 + px0, y0 + py0
    crop = rgb_p[ys:ys + (y1 - y0), xs:xs + (x1 - x0)]
    mcrop = msk_p[ys:ys + (y1 - y0), xs:xs + (x1 - x0)]
    a = (mcrop > 0)[..., None].astype(np.float32)
    comp = (crop.astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    interp = cv2.INTER_AREA if comp.shape[0] > size else cv2.INTER_LINEAR
    img = cv2.resize(comp, (size, size), interpolation=interp)
    msk = cv2.resize(mcrop * 255, (size, size), interpolation=cv2.INTER_NEAREST)

    def uv(px):
        px = np.asarray(px, np.float64)
        return np.stack([(px[:, 0] - x0) / max(x1 - x0, 1),
                         (px[:, 1] - y0) / max(y1 - y0, 1)], axis=1).astype(np.float32)
    if fill is None:
        return img, msk, uv

    ys_, xs_ = np.nonzero(msk > 127)
    bx0, bx1, by0, by1 = xs_.min(), xs_.max() + 1, ys_.min(), ys_.max() + 1
    side = max(bx1 - bx0, by1 - by0) / fill
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    bx, by = cx - side / 2, cy - side / 2
    box = tuple(int(round(v)) for v in (bx, by, bx + side, by + side))
    S = box[2] - box[0]
    canvas = Image.new("RGB", (S, S), (255, 255, 255))
    canvas.paste(Image.fromarray(img), (-box[0], -box[1]))
    mcan = Image.new("L", (S, S), 0)
    mcan.paste(Image.fromarray(msk), (-box[0], -box[1]))

    def uv2(px):
        u = uv(px).astype(np.float64)
        return np.stack([(u[:, 0] * size - box[0]) / S,
                         (u[:, 1] * size - box[1]) / S], 1).astype(np.float32)
    return (np.asarray(canvas.resize((size, size), Image.LANCZOS)),
            np.asarray(mcan.resize((size, size), Image.NEAREST)), uv2)


# ---------------------------------------------------------------------------- build

def build(rgb: np.ndarray, mask: np.ndarray, depth_m: np.ndarray, K: np.ndarray, *,
          sor: bool = False, bbox=None, seed: int = 0, index: int = 0) -> Observation | None:
    """rgb [H,W,3] uint8; mask [H,W] bool; depth_m [H,W] meters (0 or NaN = none);
    K [3,3]. Returns None when the object has too few valid depth pixels.

    sor: outlier removal for raw sensor depth.
    bbox: [x, y, w, h] for the crop, default from the mask.
    seed, index: seed the point and anchor sampling.
    """
    mask = np.asarray(mask).astype(bool)
    depth, info = screen_depth(depth_m, mask, K, sor=sor)
    if np.isfinite(depth).sum() < 64:
        return None
    rng = np.random.default_rng(np.random.SeedSequence([seed, index + 1]))
    view = _partial_cloud(depth, np.asarray(K, np.float64), rng)
    if view is None:
        return None

    mn, mx = view["cond_points"].min(axis=0), view["cond_points"].max(axis=0)
    center = ((mn + mx) / 2.0).astype(np.float32)
    s_n = (2.0 * NORM_HALF_EXTENT) / max(float((mx - mn).max()), 1e-8)
    t_n = (-s_n * center).astype(np.float32)
    cn = lambda p: (np.asarray(p, np.float32) * np.float32(s_n) + t_n).astype(np.float32)  # noqa: E731

    img, msk, to_uv = crop_image(rgb, mask, bbox or bbox_from_mask(mask), FILL)
    pix_xy = view["anchor_pix"][:, ::-1].astype(np.float64) + 0.5      # (row, col) -> (x, y)
    return Observation(
        image=img, mask=msk,
        cond_points=cn(view["cond_points"]),
        cond_normals=np.asarray(view["cond_normals"], np.float32),
        anchor_points_cam=cn(view["anchor_points"]),
        anchor_normals_cam=np.asarray(view["anchor_normals"], np.float32),
        anchor_uv=to_uv(pix_xy), norm_s=float(s_n), norm_t=t_n, screen_info=info)


def to_batch(obs_list) -> dict:
    """Observations -> the tensors `sampler.sample_latents` takes."""
    import torch
    st = lambda f: torch.from_numpy(np.stack([f(o) for o in obs_list]))  # noqa: E731
    return dict(
        image=st(lambda o: o.image.astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2).contiguous(),
        mask=st(lambda o: o.mask.astype(np.float32) / 255.0)[:, None],
        cond_points=st(lambda o: o.cond_points), cond_normals=st(lambda o: o.cond_normals),
        anchor_points_cam=st(lambda o: o.anchor_points_cam),
        anchor_normals_cam=st(lambda o: o.anchor_normals_cam),
        anchor_uv=st(lambda o: o.anchor_uv))
