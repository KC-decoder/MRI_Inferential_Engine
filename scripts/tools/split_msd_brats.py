"""Split an MSD Task01 4D BraTS volume into per-sequence 3D NIfTIs named by sequence.

MSD channel order (dataset.json): 0 FLAIR, 1 T1w, 2 T1gd, 3 T2w.
Output names follow the platform's sequence vocabulary: FLAIR, T1, T1c, T2.
Usage: python split_msd_brats.py MSD_DIR OUT_DIR CASE [CASE...]
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

MSD_TO_PLATFORM = {"FLAIR": "FLAIR", "T1w": "T1", "t1gd": "T1c", "T2w": "T2"}


def main(msd, out, cases):
    msd, out = Path(msd), Path(out)
    modality = json.loads((msd / "dataset.json").read_text())["modality"]
    for case in cases:
        img = nib.load(msd / "imagesTr" / f"{case}.nii.gz")
        data = np.asarray(img.dataobj)
        d = out / case
        d.mkdir(parents=True, exist_ok=True)
        for idx, name in modality.items():
            v = nib.Nifti1Image(data[..., int(idx)].astype(np.float32), img.affine)
            v.set_qform(img.affine, 1)
            v.set_sform(img.affine, 1)
            nib.save(v, d / f"{MSD_TO_PLATFORM[name]}.nii.gz")
        lab = msd / "labelsTr" / f"{case}.nii.gz"
        if lab.exists():
            nib.save(nib.load(lab), d / "label_msd.nii.gz")
        print("wrote", d)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
