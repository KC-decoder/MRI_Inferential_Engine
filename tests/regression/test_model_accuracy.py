"""GPU regression tests: adapters vs ground truth and vs the stock upstream tool.

Thresholds are set conservatively below the values measured on 2026-11-30
(see IMPLEMENTATION_STATUS.md) so that silent degradations (wrong channel order,
geometry, precision, preprocessing) fail loudly.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from models.registry import create_model  # noqa: E402
from services.ingestion.volume import Study, load_nifti  # noqa: E402

TS = ROOT / "data/samples/totalseg_mri"
BR = ROOT / "data/samples/brats_split"
DEV0 = "cuda:0"
DEV1 = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"


def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


@pytest.fixture(scope="module")
def ts():
    m = create_model("totalsegmentator_mri")
    m.load(DEV0)
    yield m
    m.unload()


@pytest.mark.skipif(not TS.exists(), reason="make data")
@pytest.mark.parametrize("case,min_liver,min_kidney", [("s0016", 0.95, 0.75), ("s0002", 0.92, 0.9)])
def test_totalseg_vs_ground_truth(ts, case, min_liver, min_kidney):
    v = load_nifti(TS / case / "mri.nii.gz")
    seg, _ = ts.run(Study(case, {"image": v}))
    assert seg.labelmap.shape == v.data.shape and np.allclose(seg.affine, v.affine)
    inv = {n: k for k, n in seg.label_names.items()}
    g = lambda n: np.asarray(nib.load(TS / case / "segmentations" / f"{n}.nii.gz").dataobj) > 0  # noqa: E731
    assert dice(seg.labelmap == inv["liver"], g("liver")) >= min_liver
    for k in ("kidney_left", "kidney_right"):
        assert dice(seg.labelmap == inv[k], g(k)) >= min_kidney


@pytest.mark.skipif(not (ROOT / "artifacts/baseline/s0016_total_mr.nii.gz").exists(), reason="no stock baseline")
def test_totalseg_matches_stock_cli(ts):
    """Adapter reuses upstream pre/post-processing exactly. Upstream autotunes cuDNN (non-deterministic,
    ~0.002% voxels between processes); we run deterministic kernels, so allow <= 1e-4 voxel fraction."""
    v = load_nifti(TS / "s0016" / "mri.nii.gz")
    seg, _ = ts.run(Study("s0016", {"image": v}))
    base = np.asarray(nib.load(ROOT / "artifacts/baseline/s0016_total_mr.nii.gz").dataobj)
    assert (base != seg.labelmap).mean() <= 1e-4


def test_totalseg_deterministic_repeat(ts):
    v = load_nifti(TS / "s0038" / "mri.nii.gz")
    a, _ = ts.run(Study("a", {"image": v}))
    b, _ = ts.run(Study("b", {"image": v}))
    assert np.array_equal(a.labelmap, b.labelmap)


@pytest.fixture(scope="module")
def brats():
    m = create_model("monai_brats_mri")
    m.load(DEV1)
    yield m
    m.unload()


@pytest.mark.skipif(not BR.exists(), reason="make data")
@pytest.mark.parametrize("case", ["BRATS_001", "BRATS_002", "BRATS_003"])
def test_brats_vs_ground_truth(brats, case):
    vols = {s: load_nifti(BR / case / f"{s}.nii.gz", name=s) for s in ["T1c", "T1", "T2", "FLAIR"]}
    seg, _ = brats.run(Study(case, vols))
    gt = np.asarray(nib.load(BR / case / "label_msd.nii.gz").dataobj)  # MSD: 1 edema, 2 non-enh, 3 enh
    lab = seg.labelmap  # 1 TC core, 2 edema, 4 ET
    assert dice(lab > 0, gt > 0) >= 0.85  # WT
    assert dice(np.isin(lab, [1, 4]), np.isin(gt, [2, 3])) >= 0.80  # TC
    assert dice(lab == 4, gt == 3) >= 0.80  # ET


@pytest.mark.skipif(not BR.exists(), reason="make data")
def test_brats_channel_order_is_by_name(brats):
    """Supplying the same volumes in a different dict order must not change the output."""
    names = ["T1c", "T1", "T2", "FLAIR"]
    vols = {s: load_nifti(BR / "BRATS_002" / f"{s}.nii.gz", name=s) for s in names}
    a, _ = brats.run(Study("a", vols))
    b, _ = brats.run(Study("b", {k: vols[k] for k in reversed(names)}))
    assert np.array_equal(a.labelmap, b.labelmap)
