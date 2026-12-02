"""Volume / study loading with explicit spatial-geometry validation.

Conventions
-----------
* All in-memory volumes are stored as NIfTI-style arrays indexed (i, j, k) with a
  4x4 *RAS* affine mapping voxel index -> RAS+ millimetres (nibabel convention).
* DICOM geometry is LPS+.  Conversion: RAS = diag(-1, -1, 1) @ LPS.
* Missing or inconsistent spatial metadata raises GeometryError; nothing is guessed.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import pydicom

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


class GeometryError(ValueError):
    """Raised when spatial metadata is missing, inconsistent or incompatible."""


class InputValidationError(ValueError):
    """Raised when a study does not satisfy a model's input requirements."""


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


@dataclass
class Volume:
    """A single 3D scalar volume with geometry and provenance."""

    data: np.ndarray  # (i, j, k)
    affine: np.ndarray  # 4x4, voxel -> RAS mm
    name: str = "image"  # sequence name e.g. T1, T1c, T2, FLAIR
    source_files: list[str] = field(default_factory=list)
    source_hashes: dict[str, str] = field(default_factory=dict)
    series_uid: str | None = None
    study_uid: str | None = None
    # DICOM only: SOPInstanceUID / file per k-index, in the same order as data[..., k]
    slice_sop_uids: list[str] = field(default_factory=list)
    slice_files: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(float(x) for x in np.linalg.norm(self.affine[:3, :3], axis=0))

    @property
    def voxel_volume_mm3(self) -> float:
        return float(abs(np.linalg.det(self.affine[:3, :3])))

    @property
    def axcodes(self) -> str:
        return "".join(nib.aff2axcodes(self.affine))

    def to_nifti(self, dtype=None) -> nib.Nifti1Image:
        d = self.data if dtype is None else self.data.astype(dtype)
        img = nib.Nifti1Image(d, self.affine)
        img.set_qform(self.affine, code=1)
        img.set_sform(self.affine, code=1)
        return img


@dataclass
class Study:
    """One or more co-acquired volumes belonging to a study."""

    study_id: str
    volumes: dict[str, Volume]
    study_uid: str | None = None
    source_format: str = "nifti"  # nifti | dicom

    def primary(self) -> Volume:
        return next(iter(self.volumes.values()))


# --------------------------------------------------------------------------- NIfTI
def load_nifti(path: str | Path, name: str = "image") -> Volume:
    path = Path(path)
    img = nib.load(str(path))
    if img.ndim != 3:
        raise GeometryError(f"{path.name}: expected a 3D volume, got shape {img.shape}")
    qc, sc = int(img.header["qform_code"]), int(img.header["sform_code"])
    if qc == 0 and sc == 0:
        raise GeometryError(f"{path.name}: neither qform nor sform set; refusing to guess orientation")
    affine = img.affine.astype(np.float64)
    if abs(np.linalg.det(affine[:3, :3])) < 1e-6:
        raise GeometryError(f"{path.name}: singular affine")
    data = np.asanyarray(img.dataobj)
    return Volume(
        data=data,
        affine=affine,
        name=name,
        source_files=[str(path)],
        source_hashes={path.name: sha256_file(path)},
        meta={"qform_code": qc, "sform_code": sc},
    )


# --------------------------------------------------------------------------- DICOM
def _f(ds, tag, n=None):
    v = getattr(ds, tag, None)
    if v is None:
        return None
    arr = np.array([float(x) for x in (v if isinstance(v, (list, pydicom.multival.MultiValue)) else [v])])
    if n is not None and arr.size != n:
        return None
    return arr


def read_dicom_headers(paths: Iterable[str | Path]) -> list[tuple[str, pydicom.Dataset]]:
    out = []
    for p in paths:
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
        except Exception:
            continue
        if "SOPClassUID" in ds:
            out.append((str(p), ds))
    return out


def group_series(paths: Iterable[str | Path]) -> dict[str, list[tuple[str, pydicom.Dataset]]]:
    groups: dict[str, list] = {}
    for p, ds in read_dicom_headers(paths):
        groups.setdefault(str(ds.SeriesInstanceUID), []).append((p, ds))
    return groups


def dicom_series_to_volume(
    files: list[tuple[str, pydicom.Dataset]] | list[str],
    name: str | None = None,
    spacing_rtol: float = 0.01,
) -> Volume:
    """Convert one single-frame DICOM series to a Volume (RAS affine).

    Validates: single series, consistent orientation / pixel spacing / matrix,
    unique slice positions, uniform slice spacing (detects missing slices).
    """
    if files and isinstance(files[0], (str, Path)):
        files = read_dicom_headers(files)  # type: ignore[arg-type]
    if not files:
        raise GeometryError("no readable DICOM instances")
    uids = {str(ds.SeriesInstanceUID) for _, ds in files}
    if len(uids) != 1:
        raise GeometryError(f"expected one series, got {len(uids)}")
    if any(int(getattr(ds, "NumberOfFrames", 1) or 1) > 1 for _, ds in files):
        raise GeometryError("multi-frame (enhanced) DICOM not supported by this converter")

    iops, pss, shapes, ipps = [], [], set(), []
    for p, ds in files:
        iop, ipp, ps = _f(ds, "ImageOrientationPatient", 6), _f(ds, "ImagePositionPatient", 3), _f(ds, "PixelSpacing", 2)
        if iop is None or ipp is None or ps is None:
            raise GeometryError(f"{Path(p).name}: missing ImageOrientationPatient/ImagePositionPatient/PixelSpacing")
        iops.append(iop)
        ipps.append(ipp)
        pss.append(ps)
        shapes.add((int(ds.Rows), int(ds.Columns)))
    iops, ipps, pss = np.array(iops), np.array(ipps), np.array(pss)
    if len(shapes) != 1:
        raise GeometryError(f"inconsistent matrix sizes in series: {shapes}")
    if np.abs(iops - iops[0]).max() > 1e-4:
        raise GeometryError("inconsistent ImageOrientationPatient within series (localizer or multi-stack?)")
    if np.abs(pss - pss[0]).max() > 1e-4:
        raise GeometryError("inconsistent PixelSpacing within series")

    row_dir, col_dir = iops[0][:3], iops[0][3:]
    if abs(np.dot(row_dir, col_dir)) > 1e-3:
        raise GeometryError("ImageOrientationPatient row/column cosines not orthogonal")
    normal = np.cross(row_dir, col_dir)
    proj = ipps @ normal
    order = np.argsort(proj)
    proj_sorted = proj[order]
    n = len(files)

    if n > 1:
        d = np.diff(proj_sorted)
        if np.any(d < 1e-3):
            raise GeometryError(
                "duplicate slice positions (multi-echo / multi-phase / repeated acquisition); split the series first"
            )
        med = float(np.median(d))
        if np.any(np.abs(d - med) > spacing_rtol * med + 1e-3):
            gaps = int(np.sum(np.abs(d - med) > spacing_rtol * med + 1e-3))
            raise GeometryError(
                f"non-uniform slice spacing ({gaps} irregular gaps; median {med:.4f} mm, "
                f"min {d.min():.4f}, max {d.max():.4f}) – missing slices or variable spacing"
            )
        # slices must lie on the normal line (no in-plane drift)
        first, last = ipps[order[0]], ipps[order[-1]]
        step = (last - first) / (n - 1)
    else:
        st = _f(files[0][1], "SliceThickness", 1)
        if st is None:
            raise GeometryError("single-slice series without SliceThickness")
        step = normal * float(st[0])
        first = ipps[0]

    ps = pss[0]  # [row spacing (between rows), column spacing (between columns)]
    lps = np.eye(4)
    lps[:3, 0] = row_dir * ps[1]  # index i = column index -> moves along row direction
    lps[:3, 1] = col_dir * ps[0]  # index j = row index    -> moves along column direction
    lps[:3, 2] = step
    lps[:3, 3] = first
    affine = LPS_TO_RAS @ lps

    data = None
    sop, sfiles = [], []
    slope_icpt = set()
    for idx, k in enumerate(order):
        p, _ = files[k]
        ds = pydicom.dcmread(p)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        icpt = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        slope_icpt.add((slope, icpt))
        arr = arr * slope + icpt
        if data is None:
            data = np.zeros((arr.shape[1], arr.shape[0], n), dtype=np.float32)
        data[:, :, idx] = arr.T  # (rows, cols) -> (i=col, j=row)
        sop.append(str(ds.SOPInstanceUID))
        sfiles.append(p)

    ds0 = files[order[0]][1]
    if all(s == (1.0, 0.0) for s in slope_icpt) and np.all(np.mod(data, 1) == 0):
        data = data.astype(np.int16 if data.min() >= -32768 and data.max() < 32768 else np.int32)
    return Volume(
        data=data,
        affine=affine,
        name=name or identify_sequence(ds0),
        source_files=sfiles,
        source_hashes={Path(p).name: sha256_file(p) for p in sfiles},
        series_uid=str(ds0.SeriesInstanceUID),
        study_uid=str(ds0.StudyInstanceUID),
        slice_sop_uids=sop,
        slice_files=sfiles,
        meta={
            "SeriesDescription": str(getattr(ds0, "SeriesDescription", "")),
            "Modality": str(getattr(ds0, "Modality", "")),
            "rescale": sorted(slope_icpt),
            "slice_spacing_mm": float(np.linalg.norm(step)),
        },
    )


# --------------------------------------------------------------------------- sequences
_SEQ_RULES = [
    ("FLAIR", r"flair|\bdark.?fluid|\btirm\b"),
    ("T1c", r"(t1|mprage|spgr|vibe|lava).*(post|\+c|gd|gad|contrast|\bce\b)|(post|gd|gad|contrast).*(t1)|t1gd|t1ce|t1c\b"),
    ("T2", r"\bt2(?!\*)|t2w|t2_|haste|ssfse"),
    ("T1", r"\bt1|t1w|mprage|spgr|vibe|lava|dixon"),
    ("DWI", r"dwi|diffusion|\badc\b|trace"),
]


def identify_sequence(ds_or_desc) -> str:
    """Heuristic MRI sequence label from SeriesDescription/ProtocolName.

    Returns one of FLAIR, T1c, T2, T1, DWI or UNKNOWN.  This is a heuristic:
    BraTS-style routing requires explicit sequence names from the caller.
    """
    if isinstance(ds_or_desc, str):
        text = ds_or_desc
    else:
        text = " ".join(str(getattr(ds_or_desc, t, "")) for t in ("SeriesDescription", "ProtocolName", "SequenceName"))
    t = text.lower()
    for label, pat in _SEQ_RULES:
        if re.search(pat, t):
            return label
    return "UNKNOWN"


def same_grid(a: Volume, b: Volume, atol: float = 1e-3) -> bool:
    return a.data.shape == b.data.shape and np.allclose(a.affine, b.affine, atol=atol)
