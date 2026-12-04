# Modified by the Trac3R authors (2026) from the Tencent Hunyuan3D-2.1 file models/autoencoders/surface_extractors.py. See LICENSE and Notice.txt.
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

"""Marching cubes on an occupancy-logit grid."""

from typing import Union, Tuple, List

import numpy as np
from skimage import measure


class Latent2MeshOutput:
    def __init__(self, mesh_v=None, mesh_f=None):
        self.mesh_v = mesh_v
        self.mesh_f = mesh_f


class SurfaceExtractor:
    def _compute_box_stat(self, bounds: Union[Tuple[float], List[float], float], octree_resolution: int):
        """bounds (half side, or [xmin, ymin, zmin, xmax, ymax, zmax]) -> (grid_size, bbox_min, bbox_size)."""
        if isinstance(bounds, float):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]

        bbox_min, bbox_max = np.array(bounds[0:3]), np.array(bounds[3:6])
        bbox_size = bbox_max - bbox_min
        grid_size = [int(octree_resolution) + 1, int(octree_resolution) + 1, int(octree_resolution) + 1]
        return grid_size, bbox_min, bbox_size

    def run(self, grid_logit, **kwargs):
        """One grid [R+1, R+1, R+1] -> (vertices [V, 3] in box coordinates, faces [F, 3])."""
        raise NotImplementedError

    def __call__(self, grid_logits, **kwargs):
        """Grids [B, R+1, R+1, R+1] -> list of B `Latent2MeshOutput`, None where extraction fails."""
        outputs = []
        for i in range(grid_logits.shape[0]):
            try:
                vertices, faces = self.run(grid_logits[i], **kwargs)
                vertices = vertices.astype(np.float32)
                faces = np.ascontiguousarray(faces)
                outputs.append(Latent2MeshOutput(mesh_v=vertices, mesh_f=faces))

            except Exception:
                import traceback
                traceback.print_exc()
                outputs.append(None)

        return outputs


def _cell_mask(fin):
    """skimage `mask` that meshes exactly the cells whose 8 corners are True in `fin`.

    skimage's Lewiner marching cubes reads the mask of a cell at its highest corner
    (x+1, y+1, z+1), so the all-corners-finite flag of the cell with lowest corner
    (x, y, z) is stored at (x+1, y+1, z+1).
    """
    c = fin[:-1, :-1, :-1] & fin[1:, :-1, :-1] & fin[:-1, 1:, :-1] & fin[:-1, :-1, 1:] \
        & fin[1:, 1:, :-1] & fin[1:, :-1, 1:] & fin[:-1, 1:, 1:] & fin[1:, 1:, 1:]
    m = np.zeros_like(fin)
    m[1:, 1:, 1:] = c
    return m


class MCSurfaceExtractor(SurfaceExtractor):
    """skimage marching cubes (Lewiner) at `mc_level`, on a grid that may be partly
    evaluated (NaN = not evaluated, as from `HierarchicalVolumeDecoding`): only
    cells with 8 finite corners are meshed."""

    def run(self, grid_logit, *, mc_level, bounds, octree_resolution, **kwargs):
        g = grid_logit.float().cpu().numpy()
        fin = np.isfinite(g)
        if fin.all():
            vertices, faces, _, _ = measure.marching_cubes(g, mc_level, method="lewiner")
        else:
            mask = _cell_mask(fin)
            g = np.where(fin, g, np.float32(mc_level - 1.0))   # masked out; keeps the array finite
            vertices, faces, _, _ = measure.marching_cubes(g, mc_level, method="lewiner", mask=mask)
        grid_size, bbox_min, bbox_size = self._compute_box_stat(bounds, octree_resolution)
        vertices = vertices / grid_size * bbox_size + bbox_min
        return vertices, faces
