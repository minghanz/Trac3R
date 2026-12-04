"""Remove depth points that do not belong to the object.

Two steps on the masked depth map, both on the back-projected cloud:
  sor_screen      statistical outlier removal (optional; for raw sensor depth).
  cluster_screen  keep the largest connected component and the components close
                  to it; if that keeps too little, keep the nearest depth layer.
Removed pixels are set to +inf.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _back_project(depth_m, mask, K):
    ys, xs = np.nonzero(mask & np.isfinite(depth_m))
    z = depth_m[ys, xs].astype(np.float64)
    pts = np.stack([(xs - K[0, 2]) * z / K[0, 0],
                    (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
    return ys, xs, pts


def sor_screen(depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray,
               k: int = 16, std_ratio: float = 2.0) -> tuple[np.ndarray, dict]:
    """Drop points whose mean distance to their k nearest neighbors exceeds
    median + std_ratio * (1.4826 * MAD) of that distance over the object."""
    ys, xs = np.nonzero(mask & np.isfinite(depth_m))
    if len(ys) < max(64, k + 1):
        return depth_m, {"sor_removed": 0.0}
    ys, xs, pts = _back_project(depth_m, mask, K)
    d, _ = cKDTree(pts).query(pts, k=k + 1)
    mean_nn = d[:, 1:].mean(axis=1)
    med = float(np.median(mean_nn))
    sig = float(1.4826 * np.median(np.abs(mean_nn - med))) + 1e-12
    bad = mean_nn > med + std_ratio * sig
    out = depth_m.copy()
    out[ys[bad], xs[bad]] = np.inf
    return out, {"sor_removed": float(bad.mean())}


def _nearest_layer(pts: np.ndarray, gap_rel: float = 0.05, min_mass: float = 0.05,
                   min_points: int = 64) -> np.ndarray:
    """Split the sorted depths at gaps larger than gap_rel x median depth; keep the
    nearest segment holding at least min_mass of the points."""
    n = len(pts)
    if n < 2:
        return np.ones(n, bool)
    z = pts[:, 2]
    gap = gap_rel * float(np.median(z))
    order = np.argsort(z)
    cut = np.nonzero(np.diff(z[order]) > gap)[0]
    for s0, e0 in zip(np.r_[0, cut + 1], np.r_[cut + 1, n]):
        if e0 - s0 >= min_mass * n:
            if e0 - s0 < min_points:
                break
            keep = np.zeros(n, bool)
            keep[order[s0:e0]] = True
            return keep
    return np.ones(n, bool)


def cluster_screen(depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray,
                   mult: float = 6.0, near_rel: float = 0.5,
                   min_keep: float = 0.7) -> tuple[np.ndarray, dict]:
    """Link points closer than mult x the median 5-nearest-neighbor distance.
    Keep the largest component and every component whose nearest point is within
    near_rel x the largest component's extent. If less than min_keep of the points
    survive, keep the nearest depth layer instead."""
    ys, xs = np.nonzero(mask & np.isfinite(depth_m))
    if len(ys) < 64:
        return depth_m, {"cluster_removed": 0.0, "screen_bailed": False}
    ys, xs, pts = _back_project(depth_m, mask, K)
    n = len(pts)

    tree = cKDTree(pts)
    dk, _ = tree.query(pts, k=6)
    eps = mult * float(np.median(dk[:, 1:].mean(axis=1)))
    pairs = tree.query_pairs(eps, output_type="ndarray")
    if not len(pairs):
        return depth_m, {"cluster_removed": 0.0, "screen_bailed": False}
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_comp, lab = connected_components(g, directed=False)
    big = int(np.argmax(np.bincount(lab, minlength=n_comp)))

    p_big = pts[lab == big]
    ext_big = float((p_big.max(0) - p_big.min(0)).max())
    tree_big = cKDTree(p_big)
    keep_comp = {big}
    for c in range(n_comp):
        if c != big and float(tree_big.query(pts[lab == c])[0].min()) <= near_rel * ext_big:
            keep_comp.add(c)
    keep = np.isin(lab, list(keep_comp))

    bailed = bool(keep.mean() < min_keep)
    if bailed:
        keep = _nearest_layer(pts)
    info = {"cluster_removed": float(1.0 - keep.mean()), "screen_bailed": bailed}
    if keep.all():
        return depth_m, info
    out = depth_m.copy()
    out[ys[~keep], xs[~keep]] = np.inf
    return out, info
