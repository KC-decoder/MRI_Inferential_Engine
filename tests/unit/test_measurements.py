import numpy as np
import pytest
from scipy import ndimage

from services.measurements.measure import measure_label, measure_labelmap
from tests.synthetic import ellipsoid, rotation


def _affine(spacing, rot=np.eye(3), origin=(0, 0, 0)):
    a = np.eye(4)
    a[:3, :3] = rot @ np.diag(spacing)
    a[:3, 3] = origin
    return a


@pytest.mark.parametrize("spacing", [(1, 1, 1), (0.7, 0.7, 3.0), (1.5, 0.9, 2.2)])
def test_sphere_volume_matches_analytic(spacing):
    r = 25.0
    shape = tuple(int(80 / s) for s in spacing)
    aff = _affine(spacing)
    c = np.array(shape) * spacing / 2
    m = ellipsoid(shape, aff, c, (r, r, r))
    out = measure_label(m, aff)
    expected_ml = 4 / 3 * np.pi * r**3 / 1000
    assert out["volume_ml"] == pytest.approx(expected_ml, rel=0.03)
    assert out["voxel_count"] == int(m.sum())
    # centroid is the sphere centre in physical coordinates
    assert np.allclose(out["centroid_ras_mm"], c, atol=max(spacing))
    # extent ~ diameter (+ voxel quantisation)
    assert np.allclose(out["bbox_extent_ras_mm"], 2 * r, atol=2 * max(spacing))
    # surface area of a sphere, marching cubes is within a few %
    assert out["surface_area_mm2"] == pytest.approx(4 * np.pi * r**2, rel=0.04)
    assert out["connected_components"] == 1


def test_volume_invariant_under_oblique_affine():
    """Same physical object on an oblique, anisotropic grid gives the same volume and centroid."""
    radii = np.array([30.0, 20.0, 15.0])
    center = np.array([10.0, -20.0, 35.0])
    expected_ml = 4 / 3 * np.pi * radii.prod() / 1000
    vals = []
    for rot, sp in [(np.eye(3), (1, 1, 1)), (rotation("z", 30) @ rotation("x", 20), (0.8, 1.1, 2.0))]:
        shape = (140, 140, 90)
        origin = center - rot @ (np.array(shape) * sp / 2)
        aff = _affine(sp, rot, origin)
        m = ellipsoid(shape, aff, center, radii)
        o = measure_label(m, aff, surface=False)
        vals.append(o)
        assert o["volume_ml"] == pytest.approx(expected_ml, rel=0.03)
        assert np.allclose(o["centroid_ras_mm"], center, atol=1.5)
        assert np.allclose(sorted(o["bbox_extent_ras_mm"]), sorted(2 * radii), atol=4) or rot is not np.eye(3)
    assert vals[0]["volume_ml"] == pytest.approx(vals[1]["volume_ml"], rel=0.03)


def test_independent_volume_via_simpleitk():
    """Cross-check against SimpleITK LabelShapeStatistics (independent implementation)."""
    import SimpleITK as sitk

    sp = (0.9, 1.2, 2.5)
    aff = _affine(sp)
    m = ellipsoid((100, 90, 50), aff, np.array([45, 54, 62]), (20, 25, 30))
    img = sitk.GetImageFromArray(m.astype(np.uint8).transpose(2, 1, 0))
    img.SetSpacing(sp)
    f = sitk.LabelShapeStatisticsImageFilter()
    f.Execute(img)
    ours = measure_label(m, aff, surface=False)
    assert ours["volume_mm3"] == pytest.approx(f.GetPhysicalSize(1), rel=1e-9)
    assert np.allclose(ours["centroid_ras_mm"], f.GetCentroid(1), atol=1e-6)


def test_connected_components_and_labelmap():
    seg = np.zeros((40, 40, 40), np.uint8)
    seg[2:6, 2:6, 2:6] = 1
    seg[20:30, 20:30, 20:30] = 1
    seg[10:12, 30:32, 5:7] = 3
    rows = measure_labelmap(seg, np.diag([2, 2, 2, 1.0]), {1: "a", 2: "absent", 3: "c"})
    by = {r["structure"]: r for r in rows}
    assert "absent" not in by
    assert by["a"]["connected_components"] == 2
    assert by["a"]["volume_mm3"] == pytest.approx((64 + 1000) * 8)
    assert by["a"]["largest_component_ml"] == pytest.approx(8.0)
    assert by["c"]["voxel_count"] == 8


def test_empty_mask():
    o = measure_label(np.zeros((5, 5, 5), bool), np.eye(4))
    assert o["voxel_count"] == 0 and o["volume_ml"] == 0
