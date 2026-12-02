"""Physical-geometry measurements of label maps.

All quantities are derived from the voxel->world affine (mm), never from raw
pixel counts alone.  Oblique / anisotropic geometries are handled by
transforming through the full affine.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

MEASUREMENT_ALGORITHM_VERSION = "1.1.0"  # 1.1.0: Gaussian-smoothed (sigma=1 voxel) marching cubes for surface area


def _surface_area_mm2(mask: np.ndarray, affine: np.ndarray) -> float | None:
    from skimage.measure import marching_cubes, mesh_surface_area

    if mask.sum() < 2:
        return None
    # pad so closed surfaces are produced at the volume border; smoothing (sigma = 1 voxel) removes the
    # staircase bias of binary marching cubes (+9..21% on phantoms -> within 3%, see tests/unit)
    m = ndimage.gaussian_filter(np.pad(mask.astype(np.float32), 4), 1.0)  # pad = kernel radius (truncate 4 sigma)
    try:
        verts, faces, _, _ = marching_cubes(m, level=0.5)
    except (RuntimeError, ValueError):
        return None
    verts_world = (verts - 4.0) @ affine[:3, :3].T  # linear part only; translation irrelevant for area
    return float(mesh_surface_area(verts_world, faces))


def measure_label(mask: np.ndarray, affine: np.ndarray, surface: bool = True, offset=(0, 0, 0)) -> dict:
    """`mask` may be a crop of the full grid; `offset` is the voxel index of mask[0, 0, 0] in the full grid."""
    vox_vol = float(abs(np.linalg.det(affine[:3, :3])))
    count = int(mask.sum())
    out = {
        "voxel_count": count,
        "voxel_volume_mm3": vox_vol,
        "volume_mm3": count * vox_vol,
        "volume_ml": count * vox_vol / 1000.0,
    }
    if count == 0:
        return out
    idx = np.argwhere(mask) + np.asarray(offset)
    centroid_vox = idx.mean(axis=0)
    out["centroid_ras_mm"] = [float(x) for x in (affine @ np.r_[centroid_vox, 1.0])[:3]]
    lo, hi = idx.min(axis=0) - 0.5, idx.max(axis=0) + 0.5
    corners = np.array([[a, b, c, 1.0] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    world = corners @ affine.T
    out["bbox_extent_ras_mm"] = [float(x) for x in (world[:, :3].max(0) - world[:, :3].min(0))]
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    out["bbox_extent_voxel_axes_mm"] = [float(x) for x in (hi - lo) * spacing]
    lab, ncomp = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    out["connected_components"] = int(ncomp)
    out["largest_component_ml"] = float(sizes.max() * vox_vol / 1000.0) if ncomp else 0.0
    if surface:
        out["surface_area_mm2"] = _surface_area_mm2(mask, affine)
    return out


def measure_labelmap(
    seg: np.ndarray,
    affine: np.ndarray,
    label_names: dict[int, str],
    surface: bool = True,
    include_empty: bool = False,
) -> list[dict]:
    # one pass for all labels' bounding boxes; every per-label operation then runs on its crop only
    boxes = ndimage.find_objects(seg.astype(np.int64, copy=False)) if seg.max() > 0 else []
    rows = []
    for lab, name in sorted(label_names.items()):
        box = boxes[lab - 1] if 0 < lab <= len(boxes) else None
        if box is None:
            if include_empty:
                rows.append({"label_id": int(lab), "structure": name, **measure_label(np.zeros((1, 1, 1), bool), affine)})
            continue
        m = measure_label(seg[box] == lab, affine, surface=surface, offset=[sl.start for sl in box])
        rows.append({"label_id": int(lab), "structure": name, **m})
    return rows
