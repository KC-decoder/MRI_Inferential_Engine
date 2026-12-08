import zipfile
from pathlib import Path

import numpy as np
import pydicom
import pytest

from services.ingestion.dicom_intake import (
    DicomIntakeError,
    extract_dicom_zip,
    inspect_dicom_study,
)
from tests.synthetic import write_dicom_series


def _series(tmp_path: Path, name="series"):
    volume = np.arange(16 * 12 * 10, dtype=np.int16).reshape(16, 12, 10)
    return write_dicom_series(
        tmp_path / name, volume, [1, 0, 0], [0, 1, 0], (1, 1), 2.0, [0, 0, 0]
    )


def test_valid_3d_mr_series_is_selected(tmp_path):
    files = _series(tmp_path)
    result = inspect_dicom_study(files)

    assert result["instance_count"] == 10
    assert result["selected_series_uid"] == result["series"][0]["series_uid"]
    assert result["series"][0]["eligible_for_totalseg"] is True
    assert result["series"][0]["shape"] == [16, 12, 10]


def test_mixed_patients_are_rejected_before_upload(tmp_path):
    files = _series(tmp_path)
    ds = pydicom.dcmread(files[-1])
    ds.PatientID = "OTHER-PATIENT"
    ds.save_as(files[-1], enforce_file_format=True)

    with pytest.raises(DicomIntakeError, match="PatientID") as exc:
        inspect_dicom_study(files)
    assert exc.value.code == "MULTIPLE_PATIENTS"


def test_duplicate_sop_uid_is_rejected(tmp_path):
    files = _series(tmp_path)
    first = pydicom.dcmread(files[0])
    second = pydicom.dcmread(files[1])
    second.SOPInstanceUID = first.SOPInstanceUID
    second.save_as(files[1], enforce_file_format=True)

    with pytest.raises(DicomIntakeError) as exc:
        inspect_dicom_study(files)
    assert exc.value.code == "DUPLICATE_SOP_UID"


def test_localizer_is_recorded_but_not_selected(tmp_path):
    files = _series(tmp_path)
    for path in files:
        ds = pydicom.dcmread(path)
        ds.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER"]
        ds.save_as(path, enforce_file_format=True)

    result = inspect_dicom_study(files)
    assert result["selected_series_uid"] is None
    assert result["series"][0]["eligible_for_totalseg"] is False
    assert "localizer_or_scout" in result["series"][0]["exclusion_reasons"]


def test_zip_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.dcm", b"not dicom")

    with pytest.raises(DicomIntakeError) as exc:
        extract_dicom_zip(archive, tmp_path / "out")
    assert exc.value.code == "UNSAFE_ARCHIVE_PATH"


def test_duplicate_zip_basenames_are_rejected(tmp_path):
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a/one.dcm", b"a")
        zf.writestr("b/ONE.dcm", b"b")

    with pytest.raises(DicomIntakeError) as exc:
        extract_dicom_zip(archive, tmp_path / "out")
    assert exc.value.code == "DUPLICATE_ARCHIVE_MEMBER"
