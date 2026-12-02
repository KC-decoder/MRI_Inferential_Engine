"""End-to-end tests against the running stack (`make up`).

Requires sample data (`make data`). Uses public de-identified research data only.
"""
import glob
import gzip
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import requests

ROOT = Path(__file__).resolve().parents[2]
API = os.environ.get("API_URL", "http://localhost:8100")
OHIF = os.environ.get("OHIF_URL", "http://localhost:3030")
IDC = sorted(glob.glob(str(ROOT / "data/samples/idc_dicom/**/*.dcm"), recursive=True))
BRATS = ROOT / "data/samples/brats_split/BRATS_001"

def _api_up():
    try:
        return requests.get(API + "/health", timeout=2).ok
    except Exception:
        return False


if not _api_up():
    pytest.skip("API not running (make up)", allow_module_level=True)


def wait(job_id, until=("REVIEW_REQUIRED", "COMPLETED", "FAILED", "CANCELLED"), timeout=900):
    t = time.time()
    while time.time() - t < timeout:
        j = requests.get(f"{API}/inference/jobs/{job_id}").json()
        if j["status"] in until:
            return j
        time.sleep(2)
    raise TimeoutError(job_id)


@pytest.fixture(scope="module")
def dicom_study():
    assert IDC, "run make data"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in IDC:
            z.write(f, Path(f).name)
    r = requests.post(f"{API}/studies/upload", files={"files": ("series.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def ts_job(dicom_study):
    r = requests.post(f"{API}/inference/jobs", json={"study_id": dicom_study["study_id"], "model_id": "totalsegmentator_mri"})
    assert r.status_code == 202, r.text
    return wait(r.json()["job_id"])


def test_ready():
    r = requests.get(API + "/ready").json()
    assert r["ready"] and r["checks"]["orthanc"]


def test_models():
    m = requests.get(API + "/models").json()
    assert {"totalsegmentator_mri", "monai_brats_mri"} <= set(m)


def test_dicom_ingest(dicom_study):
    assert dicom_study["source_format"] == "dicom"
    s = dicom_study["series"][0]
    assert s["modality"] == "MR" and s["n_instances"] == len(IDC) and s["orthanc_series_id"]


def test_totalseg_job_dicom_end_to_end(ts_job):
    assert ts_job["status"] == "REVIEW_REQUIRED", ts_job
    states = [e["status"] for e in ts_job["events"]]
    for s in ["QUEUED", "VALIDATING", "PREPROCESSING", "INFERENCING", "POSTPROCESSING", "MEASURING", "EXPORTING",
              "REVIEW_REQUIRED"]:
        assert s in states
    res = requests.get(f"{API}/inference/jobs/{ts_job['job_id']}/results").json()
    prov = res["provenance"]
    for k in ["inputs", "model", "model_weights_sha256", "model_config_hash", "environment", "gpu",
              "segmentation_sha256", "measurement_algorithm_version", "started_at", "finished_at"]:
        assert prov.get(k), k
    assert prov["gpu"]["name"].startswith("NVIDIA RTX PRO 4000")
    assert res["result"]["dicom_seg"]["n_segments"] > 10
    assert res["review"]["status"] == "PENDING_REVIEW"
    # segmentation preserves source geometry
    seg = requests.get(f"{API}/inference/jobs/{ts_job['job_id']}/results", params={"file": "segmentation.nii.gz"})
    img = nib.Nifti1Image.from_bytes(gzip.decompress(seg.content))
    assert img.shape == (320, 260, 88)


def test_measurements(ts_job):
    m = requests.get(f"{API}/inference/jobs/{ts_job['job_id']}/measurements").json()["model_output"]
    liver = next(r for r in m if r["structure"] == "liver")
    assert 500 < liver["volume_ml"] < 3500
    assert liver["volume_ml"] == pytest.approx(liver["voxel_count"] * liver["voxel_volume_mm3"] / 1000)
    assert liver["model"] == "totalsegmentator_mri" and liver["review_status"] == "PENDING_REVIEW"


def test_seg_visible_via_dicomweb(ts_job, dicom_study):
    """SEG and SR are in Orthanc and discoverable via QIDO-RS through the OHIF proxy."""
    uid = dicom_study["study_uid"]
    series = requests.get(f"{OHIF}/dicom-web/studies/{uid}/series").json()
    mods = {s["00080060"]["Value"][0] for s in series}
    assert {"MR", "SEG", "SR"} <= mods


def test_dedup(ts_job, dicom_study):
    r = requests.post(f"{API}/inference/jobs", json={"study_id": dicom_study["study_id"], "model_id": "totalsegmentator_mri"})
    assert r.json()["deduplicated"] and r.json()["job_id"] == ts_job["job_id"]


def test_review_correction_versioned(ts_job, dicom_study):
    jid = ts_job["job_id"]
    orig = requests.get(f"{API}/inference/jobs/{jid}/results", params={"file": "segmentation.nii.gz"}).content
    orig_sha = hashlib.sha256(orig).hexdigest()
    img = nib.Nifti1Image.from_bytes(gzip.decompress(orig))
    lab = np.asarray(img.dataobj).copy()
    names = requests.get(f"{API}/inference/jobs/{jid}/results").json()["result"]["label_names"]
    liver = next(k for k, v in names.items() if v == "liver")
    lab[lab == int(liver)] = 0  # reviewer deletes the liver label
    buf = io.BytesIO()
    corr = nib.Nifti1Image(lab, img.affine)
    corr.set_qform(img.affine, 1)
    corr.set_sform(img.affine, 1)
    buf.write(gzip.compress(corr.to_bytes()))
    r = requests.post(f"{API}/reviews", data={"job_id": jid, "status": "CORRECTED", "reviewer": "test-reviewer",
                                               "comment": "integration test edit"},
                      files={"corrected_segmentation": ("seg.nii.gz", buf.getvalue())})
    assert r.status_code == 200, r.text
    rev = r.json()
    assert rev["status"] == "CORRECTED" and rev["version"] >= 1 and rev["dicom_seg"]["n_segments"] > 0
    # original prediction untouched
    again = requests.get(f"{API}/inference/jobs/{jid}/results", params={"file": "segmentation.nii.gz"}).content
    assert hashlib.sha256(again).hexdigest() == orig_sha
    hist = requests.get(f"{API}/reviews/{dicom_study['study_id']}").json()
    assert [h["status"] for h in hist if h["job_id"] == jid][:1] == ["PENDING_REVIEW"]
    m = requests.get(f"{API}/inference/jobs/{jid}/measurements").json()
    assert all(r["structure"] != "liver" for r in m["corrected"])
    assert requests.get(f"{API}/inference/jobs/{jid}").json()["status"] == "COMPLETED"


def test_bad_correction_grid_rejected(ts_job):
    buf = gzip.compress(nib.Nifti1Image(np.zeros((10, 10, 10), np.uint8), np.eye(4)).to_bytes())
    r = requests.post(f"{API}/reviews", data={"job_id": ts_job["job_id"], "status": "CORRECTED", "reviewer": "x"},
                      files={"corrected_segmentation": ("bad.nii.gz", buf)})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "GRID_MISMATCH"


def _upload_brats(seqs):
    files = [("files", (f"{s}.nii.gz", (BRATS / f"{s}.nii.gz").read_bytes())) for s in seqs]
    r = requests.post(f"{API}/studies/upload", files=files,
                      data={"sequences": json.dumps({f"{s}.nii.gz": s for s in seqs})})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.skipif(not BRATS.exists(), reason="run make data")
def test_brats_nifti_end_to_end():
    st = _upload_brats(["T1c", "T1", "T2", "FLAIR"])
    r = requests.post(f"{API}/inference/jobs", json={"study_id": st["study_id"], "model_id": "monai_brats_mri"})
    j = wait(r.json()["job_id"])
    assert j["status"] == "REVIEW_REQUIRED", j
    m = {x["structure"]: x for x in requests.get(f"{API}/inference/jobs/{j['job_id']}/measurements").json()["model_output"]}
    gt = np.asarray(nib.load(BRATS / "label_msd.nii.gz").dataobj)
    gt_wt_ml = float((gt > 0).sum()) / 1000.0  # 1 mm isotropic
    assert m["region_WT"]["volume_ml"] == pytest.approx(gt_wt_ml, rel=0.25)


@pytest.mark.skipif(not BRATS.exists(), reason="run make data")
def test_brats_missing_sequence_rejected():
    st = _upload_brats(["T1c", "T1", "FLAIR"])
    r = requests.post(f"{API}/inference/jobs", json={"study_id": st["study_id"], "model_id": "monai_brats_mri"})
    j = wait(r.json()["job_id"])
    assert j["status"] == "FAILED" and j["error"]["code"] == "INVALID_INPUT" and "T2" in j["error"]["message"]


def test_cancel_queued(dicom_study):
    r = requests.post(f"{API}/inference/jobs", json={"study_id": dicom_study["study_id"], "model_id": "totalsegmentator_mri",
                                                     "force": True, "priority": -100, "push_to_orthanc": False})
    jid = r.json()["job_id"]
    c = requests.post(f"{API}/inference/jobs/{jid}/cancel").json()
    j = wait(jid, timeout=300)
    assert j["status"] == "CANCELLED", (c, j)
