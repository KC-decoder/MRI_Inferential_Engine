#!/usr/bin/env bash
# Fetch the minimal public, de-identified research samples used for validation.
#  * TotalSegmentator MRI v2.0.0 (Zenodo 14710732, CC BY-NC-SA 2.0): test-split s0002, s0016, s0038 (+ GT masks)
#    -> HTTP range requests into the 5.1 GB zip (only these subjects are downloaded)
#  * MSD Task01_BrainTumour (CC BY-SA 4.0): BRATS_001..003 (+ labels) -> range requests into the 7.6 GB tar
#  * NCI Imaging Data Commons, CMB-CRC (CC BY 4.0): one axial T1 abdominal MR DICOM series (88 instances)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p data/samples/totalseg_mri data/samples/msd data/samples/idc_dicom
$PY -I - <<'EOF'
from remotezip import RemoteZip
url = "https://zenodo.org/api/records/14710732/files/TotalsegmentatorMRI_dataset_v200.zip/content"
subs = ["s0002", "s0016", "s0038"]
with RemoteZip(url) as z:
    z.extract("meta.csv", "data/samples/totalseg_mri")
    for n in z.namelist():
        if any(n.startswith(s + "/") for s in subs) and not n.endswith("/"):
            z.extract(n, "data/samples/totalseg_mri")
print("TotalSegmentator MRI subjects OK")
EOF
$PY -I scripts/tools/fetch_tar_members.py https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar data/samples/msd \
  'Task01_BrainTumour/dataset.json' 'Task01_BrainTumour/*Tr/BRATS_001.nii.gz' 'Task01_BrainTumour/*Tr/BRATS_002.nii.gz' \
  'Task01_BrainTumour/*Tr/BRATS_003.nii.gz' --stop-after 7
$PY -I scripts/tools/split_msd_brats.py data/samples/msd/Task01_BrainTumour data/samples/brats_split BRATS_001 BRATS_002 BRATS_003
$PY -I - <<'EOF'
from idc_index import IDCClient
IDCClient().download_from_selection(
    seriesInstanceUID=["1.3.6.1.4.1.14519.5.2.1.1.15803460415728414258431936917033541788"],
    downloadDir="data/samples/idc_dicom", dirTemplate="%collection_id/%PatientID/%SeriesInstanceUID")
EOF
echo "sample data ready"
