#!/usr/bin/env python
"""Reconstruct every object of one RGB-D image, each placed in the camera frame.

    python scripts/run.py examples/ycbv_scene59 --sor

The input folder holds:
  rgb.png       the color image
  depth.png     16-bit depth along the optical axis in millimeters (0 = none), same size
  camera.json   {"K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]}
  masks/        one PNG per object, same size: the object's visible pixels nonzero

Writes to --out (default outputs/<input folder name>, relative to the current directory):
  <name>/           one folder per masks/<name>.png:
    mesh_camera.ply   the mesh in meters, in the camera frame (OpenCV axes:
                      x right, y down, z forward), so it overlays the depth
    mesh_object.ply   the same mesh in the model's object frame
    pose.json         object frame -> camera frame: x_cam = s * R @ x_obj + t (meters, OpenCV axes)
    input_crop.png    the image the model saw
  scene.glb         the colored point cloud of the whole depth image with every placed
                    mesh (one color per object), for viewing; glTF axes (x right, y up,
                    z towards the viewer), so a viewer opens it roughly from the camera's view
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trac3r import observation                       # noqa: E402
from trac3r.model import DEFAULT_CONFIG, load_model  # noqa: E402
from trac3r.pipeline import GL_TO_CV, predict        # noqa: E402


def read_input(folder: str):
    """Returns rgb [H,W,3] uint8, {name: mask [H,W] bool}, depth [H,W] meters (NaN = none), K."""
    rgb = np.asarray(Image.open(os.path.join(folder, "rgb.png")).convert("RGB"))
    depth = np.asarray(Image.open(os.path.join(folder, "depth.png"))).astype(np.float32) / 1000.0
    depth[depth <= 0] = np.nan
    with open(os.path.join(folder, "camera.json")) as f:
        K = np.asarray(json.load(f)["K"], np.float64)
    masks = {os.path.splitext(os.path.basename(p))[0]: np.asarray(Image.open(p).convert("L")) > 0
             for p in sorted(glob.glob(os.path.join(folder, "masks", "*.png")))}
    if not masks:
        sys.exit(f"no masks in {os.path.join(folder, 'masks')}")
    for name, m in masks.items():
        if not (rgb.shape[:2] == m.shape == depth.shape):
            sys.exit(f"rgb {rgb.shape[:2]}, masks/{name}.png {m.shape} and depth {depth.shape} must match")
    return rgb, masks, depth, K


# One color per object in scene.glb, in masks/ file order.
COLORS = [(255, 140, 0), (31, 119, 180), (44, 160, 44), (214, 39, 40), (148, 103, 189),
          (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (127, 127, 127)]


def scene_glb(rgb, depth, K, meshes, path):
    """Write the scene point cloud (every pixel with depth) and the placed meshes
    [(color index, vertices_cv, faces), ...] to one GLB."""
    import trimesh
    ys, xs = np.nonzero(np.isfinite(depth))
    z = depth[ys, xs].astype(np.float64)
    pts = np.stack([(xs + 0.5 - K[0, 2]) * z / K[0, 0], (ys + 0.5 - K[1, 2]) * z / K[1, 1], z], 1)
    colors = np.concatenate([rgb[ys, xs], np.full((len(ys), 1), 255, np.uint8)], 1)
    geoms = [trimesh.PointCloud(pts @ GL_TO_CV.T, colors=colors)]
    for k, V, F in meshes:
        mesh = trimesh.Trimesh(V @ GL_TO_CV.T, F, process=False)
        mesh.visual.vertex_colors = np.tile(np.array(COLORS[k % len(COLORS)] + (255,), np.uint8), (len(V), 1))
        geoms.append(mesh)
    trimesh.Scene(geoms).export(path)


def write_object(pred, out):
    os.makedirs(out, exist_ok=True)
    pred.export(os.path.join(out, "mesh_camera.ply"), os.path.join(out, "mesh_object.ply"))
    Image.fromarray(pred.obs.image).save(os.path.join(out, "input_crop.png"))
    R, t, s = (np.asarray(pred.sim3[k], np.float64) for k in ("R", "t", "s"))
    # Normalized OpenGL pose -> meters -> OpenCV axes.
    o = pred.obs
    pose = dict(R=(GL_TO_CV @ R).tolist(), t=(GL_TO_CV @ ((t - o.norm_t) / o.norm_s)).tolist(),
                s=float(s) / o.norm_s)
    with open(os.path.join(out, "pose.json"), "w") as f:
        json.dump(pose, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="folder with rgb.png, depth.png, camera.json, masks/")
    ap.add_argument("--out", default=None, help="output folder (default outputs/<input folder name>)")
    ap.add_argument("--sor", action="store_true",
                    help="remove isolated flying pixels first; use it for raw sensor depth")
    ap.add_argument("--weights", default=None, help="local .safetensors (default: download)")
    a = ap.parse_args()

    folder = a.input
    rgb, masks, depth, K = read_input(folder)
    obs, names = [], []
    for name, mask in masks.items():
        o = observation.build(rgb, mask, depth, K, sor=a.sor)
        if o is None:
            print(f"{name}: too few valid depth pixels, skipped")
            continue
        obs.append(o)
        names.append(name)
    if not obs:
        sys.exit("no object with enough valid depth pixels")
    model, cfg = load_model(a.weights, DEFAULT_CONFIG)
    n = cfg.inference.batch_size
    preds = [p for i in range(0, len(obs), n) for p in predict(model, cfg, obs[i:i + n])]

    out = a.out or os.path.join("outputs", os.path.basename(os.path.abspath(folder)))
    meshes = []
    for k, (name, pred) in enumerate(zip(names, preds)):
        if pred is None:
            print(f"{name}: mesh extraction failed")
            continue
        write_object(pred, os.path.join(out, name))
        meshes.append((k, pred.vertices_camera(), pred.faces))
    scene_glb(rgb, depth, K, meshes, os.path.join(out, "scene.glb"))
    print(f"wrote {out}/: {len(meshes)} of {len(masks)} objects (one folder each), scene.glb")


if __name__ == "__main__":
    main()
