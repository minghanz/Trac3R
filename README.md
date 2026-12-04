# Trac3R: Pose-Grounded 3D Object Generative Reconstruction via Point Tracing

Minghan Zhu<sup>1,2</sup>, Michael Posa<sup>1</sup> · <sup>1</sup>University of Pennsylvania, <sup>2</sup>University of Michigan

[Project page](https://trac3r-project.github.io) · [arXiv](https://arxiv.org/abs/2611.39800) · [Weights](https://huggingface.co/minghanz/Trac3R)

![Trac3R: an RGB image and its depth map in, complete posed 3-D shapes out](assets/teaser.gif)

From one image and its depth, Trac3R generates the complete shape of every object and
places it at its pose in the camera frame, at metric scale. For each object it returns a
mesh that overlays the observed depth, and the similarity transform (rotation,
translation, scale) from the shape's own frame to the camera.

## Install

Tested with Python 3.10, PyTorch 2.11 (CUDA 12.8) on an NVIDIA RTX PRO 6000.

```bash
pip install -r requirements.txt
```

The first run downloads the weights (4.0 GB, [`minghanz/Trac3R`](https://huggingface.co/minghanz/Trac3R)) and the DINOv2-large
image encoder (1.2 GB, `facebook/dinov2-large`) from the Hugging Face Hub.

## Run

```bash
python scripts/run.py examples/ycbv_scene59 --sor
```

This reconstructs every object in the folder's `masks/` (6 objects in
[examples/ycbv_scene59](examples/ycbv_scene59), a YCB-Video image). The result goes to
`outputs/ycbv_scene59/` under the current directory (`--out` to change it). `--sor` removes
isolated flying pixels; use it for raw sensor depth.

To run on your own data, make a folder with the same layout:

| File | Content |
|---|---|
| `rgb.png` | The color image |
| `depth.png` | 16-bit depth along the optical axis in millimeters, same size; 0 = no depth |
| `camera.json` | The pinhole intrinsics: `{"K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]}` |
| `masks/<name>.png` | One mask per object, same size: nonzero = the object's visible pixels (for example a SAM mask). |

The depth can come from a depth sensor or from a metric monocular depth estimator.

Outputs: one folder per mask, named after the mask file. For the example,
`masks/power_drill.png` gives `outputs/ycbv_scene59/power_drill/mesh_camera.ply` and so on.

| Output | Content |
|---|---|
| `<name>/mesh_camera.ply` | The mesh of the object of `masks/<name>.png`, in meters, in the camera frame (OpenCV axes: x right, y down, z forward) |
| `<name>/mesh_object.ply` | The same mesh in the model's object frame |
| `<name>/pose.json` | `R`, `t`, `s` with `x_cam = s * R @ x_obj + t` (meters, OpenCV axes) |
| `<name>/input_crop.png` | The image the model saw |
| `scene.glb` | The colored point cloud of the whole depth image with all placed meshes (one color per object), to view in any glTF viewer (glTF axes: y up) |

## Use from Python

```python
from trac3r import observation
from trac3r.model import load_model
from trac3r.pipeline import predict

model, cfg = load_model()                          # downloads the weights
obs = observation.build(rgb, mask, depth_m, K)     # one object; numpy arrays, depth in meters, NaN = none
pred = predict(model, cfg, [obs])[0]               # a list of objects, run as one GPU batch
pred.export("mesh_camera.ply")                     # meters, camera frame, OpenCV axes
```

## Acknowledgements

Trac3R is fine-tuned from [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), and this repository builds on its code. We train on objects from [HY3D-Bench](https://github.com/Tencent-Hunyuan/HY3D-Bench). We thank the authors of both projects for releasing them.

## Citation

```bibtex
@article{zhu2026trac3r,
  title   = {Trac3R: Pose-Grounded 3D Object Generative Reconstruction via Point Tracing},
  author  = {Zhu, Minghan and Posa, Michael},
  journal = {arXiv preprint arXiv:2611.39800},
  year    = {2026}
}
```
