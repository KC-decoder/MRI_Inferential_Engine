import numpy as np
import pytest
import SimpleITK as sitk

from services.ingestion.volume import (LPS_TO_RAS, GeometryError, dicom_series_to_volume, identify_sequence,
                                       load_nifti)
from tests.synthetic import rotation, write_dicom_series


def _vol(shape=(32, 24, 12), seed=0):
    return np.random.default_rng(seed).integers(0, 1000, shape).astype(np.float32)


def _sitk_affine(files):
    r = sitk.ImageSeriesReader()
    r.SetFileNames([str(f) for f in files])
    # SimpleITK sorts by position itself only via GDCM series lookup; pass sorted by IPP via GDCM:
    d = str(files[0].parent)
    r.SetFileNames(r.GetGDCMSeriesFileNames(d))
    im = r.Execute()
    a = np.eye(4)
    a[:3, :3] = np.array(im.GetDirection()).reshape(3, 3) * np.array(im.GetSpacing())
    a[:3, 3] = im.GetOrigin()
    return LPS_TO_RAS @ a, sitk.GetArrayFromImage(im).transpose(2, 1, 0)


@pytest.mark.parametrize("orient", ["axial", "sagittal", "coronal", "oblique"])
def test_orientation_and_order_match_simpleitk(tmp_path, orient):
    rows = {"axial": ([1, 0, 0], [0, 1, 0]), "sagittal": ([0, 1, 0], [0, 0, -1]),
            "coronal": ([1, 0, 0], [0, 0, -1])}
    if orient == "oblique":
        R = rotation("z", 25) @ rotation("x", 15)
        rd, cd = R[:, 0], R[:, 1]
    else:
        rd, cd = rows[orient]
    v = _vol()
    files = write_dicom_series(tmp_path, v, rd, cd, (0.8, 0.6), 2.5, [-100, -80, 40], shuffle=True)
    vol = dicom_series_to_volume([str(f) for f in files])
    a, arr = _sitk_affine(files)
    assert np.allclose(vol.affine, a, atol=1e-4)
    assert np.array_equal(vol.data.astype(np.float32), arr.astype(np.float32))
    # recovered exactly the generated voxel grid, independent of file order
    assert np.array_equal(vol.data.astype(np.float32), v)
    assert np.allclose(vol.spacing, (0.6, 0.8, 2.5))
    assert len(vol.slice_sop_uids) == v.shape[2]


def test_rescale_applied(tmp_path):
    v = _vol() * 0.5 - 100
    files = write_dicom_series(tmp_path, v, [1, 0, 0], [0, 1, 0], (1, 1), 3, [0, 0, 0], slope=0.5, intercept=-100)
    vol = dicom_series_to_volume([str(f) for f in files])
    assert np.allclose(vol.data, v)


def test_missing_slice_rejected(tmp_path):
    files = write_dicom_series(tmp_path, _vol(), [1, 0, 0], [0, 1, 0], (1, 1), 3, [0, 0, 0], drop=(5,))
    with pytest.raises(GeometryError, match="non-uniform slice spacing"):
        dicom_series_to_volume([str(f) for f in files])


def test_duplicate_positions_rejected(tmp_path):
    files = write_dicom_series(tmp_path, _vol(), [1, 0, 0], [0, 1, 0], (1, 1), 3, [0, 0, 0], duplicate=(4,))
    with pytest.raises(GeometryError, match="duplicate slice positions"):
        dicom_series_to_volume([str(f) for f in files])


def test_missing_orientation_rejected(tmp_path):
    import pydicom

    files = write_dicom_series(tmp_path, _vol(), [1, 0, 0], [0, 1, 0], (1, 1), 3, [0, 0, 0])
    ds = pydicom.dcmread(files[3])
    del ds.ImageOrientationPatient
    ds.save_as(files[3])
    with pytest.raises(GeometryError, match="missing ImageOrientationPatient"):
        dicom_series_to_volume([str(f) for f in files])


def test_nifti_without_orientation_rejected(tmp_path):
    import nibabel as nib

    img = nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), None)  # no qform/sform
    p = tmp_path / "x.nii.gz"
    nib.save(img, p)
    with pytest.raises(GeometryError, match="refusing to guess"):
        load_nifti(p)


@pytest.mark.parametrize("desc,label", [("AX T2 FLAIR", "FLAIR"), ("T1 POST GAD", "T1c"), ("AX T1 3D FS PRE (BH)_W", "T1"),
                                        ("t2_tse_tra", "T2"), ("ep2d_diff ADC", "DWI"), ("localizer", "UNKNOWN")])
def test_sequence_identification(desc, label):
    assert identify_sequence(desc) == label
