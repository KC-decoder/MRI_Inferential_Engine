# 05 — Data Handling, Geometry and Measurements

Correct spatial geometry is the foundation of every measurement and overlay. The platform's rule:
**never guess missing or inconsistent spatial metadata — reject the input instead.**

## 5.1 Coordinate conventions

| Item | Convention |
|---|---|
| In-memory volumes | NIfTI-style array indexed `(i, j, k)` with a 4×4 affine mapping voxel index → **RAS+ millimetres** |
| DICOM patient coordinates | **LPS+**; converted with `RAS = diag(-1, -1, 1) · LPS` |
| Output label maps | Always on the **input grid** (same shape and affine as the source volume) |

## 5.2 DICOM series → volume (`services/ingestion/volume.py`)

For a single-frame DICOM series:

1. Group instances by SeriesInstanceUID; exactly one series per conversion; multi-frame (enhanced) MR is rejected.
2. Require ImageOrientationPatient, ImagePositionPatient and PixelSpacing on **every** instance.
3. Require identical orientation, pixel spacing and matrix size across instances; row/column cosines orthogonal.
4. Slice normal `n = row × col`; sort slices by `IPP · n` (never by InstanceNumber or file name).
5. Reject duplicate positions (multi-echo / multi-phase mixed in one series).
6. Reject non-uniform spacing (> 1 % deviation from the median gap) — this catches **missing slices**.
7. Affine (LPS): column 0 = row direction × column spacing, column 1 = column direction × row spacing,
   column 2 = (last IPP − first IPP)/(n − 1), origin = first IPP; then converted to RAS.
8. Apply RescaleSlope/RescaleIntercept per slice.
9. Keep, per k-index, the SOPInstanceUID and file path — used later to reference source images in DICOM SEG/SR.

Verified identical to SimpleITK/GDCM (affine and pixel values) on the real IDC series and on synthetic
axial, sagittal, coronal and oblique series written in shuffled order.

## 5.3 NIfTI input

* At least one of qform/sform must be set — otherwise rejected ("refusing to guess orientation").
* Singular affines are rejected.
* SHA-256 of each file is recorded at upload and re-checked when the job runs.

## 5.4 Multi-sequence studies (BraTS)

Sequences must already share one voxel grid (identical shape and affine within 1e-3). The platform validates
co-registration but does **not** perform registration — misaligned inputs are rejected with an explanation.

## 5.5 Sequence identification

`identify_sequence()` labels series as FLAIR, T1c, T2, T1, DWI or UNKNOWN from SeriesDescription /
ProtocolName / SequenceName using regular expressions. It is a convenience heuristic; BraTS routing never
relies on it (callers must name sequences explicitly via `sequences` or `sequence_map`).

## 5.6 Measurements (`services/measurements/measure.py`, algorithm version 1.1.0)

| Quantity | Definition |
|---|---|
| `voxel_count` | number of voxels with the label |
| `voxel_volume_mm3` | \|det(affine[:3,:3])\| — correct for anisotropic and oblique grids |
| `volume_mm3`, `volume_ml` | voxel_count × voxel volume (÷ 1000 for mL) |
| `centroid_ras_mm` | affine applied to the mean voxel index |
| `bbox_extent_ras_mm` | world-axis extents of the voxel-corner bounding box |
| `bbox_extent_voxel_axes_mm` | extents along the image axes |
| `surface_area_mm2` | marching cubes on a Gaussian-smoothed mask (σ = 1 voxel), vertices mapped through the affine |
| `connected_components`, `largest_component_ml` | 26-connectivity labelling |

Validation: analytic spheres and ellipsoids on isotropic, anisotropic and rotated grids (volume within 3 %,
surface area within 4 %, centroid within one voxel) and exact agreement with SimpleITK `LabelShapeStatistics`
(volume, centroid). Surface area without smoothing was biased +9–21 % — fixed in v1.1.0.

## 5.7 DICOM SEG (`services/dicom_export/seg.py`)

* highdicom `Segmentation`, BINARY, one segment per label present; segment numbers 1..N.
* Segment codes from TotalSegmentator's SNOMED CT mapping (`configs/totalsegmentator_snomed_mapping.csv`),
  including laterality modifiers and display colours; BraTS labels use SNOMED Neoplasm / Edema.
* Algorithm identification records model ID and version; algorithm type `AUTOMATIC` for model output,
  `SEMIAUTOMATIC` for human-corrected versions.
* Frames reference the source SOPInstanceUIDs; empty frames omitted.
* Verified: decoding the SEG back reproduces the NIfTI label map voxel for voxel; rendered correctly in OHIF.

## 5.8 DICOM SR (`services/dicom_export/sr.py`)

Comprehensive 3D SR with a TID 1500 Measurement Report: one volumetric ROI group per segment, each referencing
its SEG segment and carrying a Volume (SNOMED 118565006) in mL.

## 5.9 Sample data

All validation data is public, de-identified research data; see [chapter 11](11-provenance-and-licenses.md).
Synthetic phantoms used in unit tests are generated in `tests/synthetic.py` and labelled SYNTHETIC.
