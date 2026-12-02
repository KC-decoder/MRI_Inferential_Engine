"""Synthetic phantoms and DICOM series for tests.

These are SYNTHETIC test fixtures (geometric shapes), not clinical data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid


def ellipsoid(shape, affine, center_mm, radii_mm):
    """Binary ellipsoid defined in world (RAS mm) coordinates, sampled at voxel centres."""
    idx = np.indices(shape).reshape(3, -1).T
    world = idx @ affine[:3, :3].T + affine[:3, 3]
    d = ((world - center_mm) / radii_mm) ** 2
    return (d.sum(1) <= 1.0).reshape(shape)


def rotation(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def write_dicom_series(out_dir: Path, volume: np.ndarray, row_dir, col_dir, pixel_spacing, slice_step_mm,
                       origin_lps, slope=1.0, intercept=0.0, drop=(), duplicate=(), shuffle=True, seed=0):
    """Write a single-frame MR series. volume indexed (col i, row j, slice k)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    row_dir, col_dir = np.asarray(row_dir, float), np.asarray(col_dir, float)
    normal = np.cross(row_dir, col_dir)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    ks = [k for k in range(volume.shape[2]) if k not in drop] + list(duplicate)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ks)) if shuffle else np.arange(len(ks))
    paths = []
    for n, oi in enumerate(order):
        k = ks[oi]
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality, ds.PatientID, ds.PatientName = "MR", "SYNTHETIC-PHANTOM", "Synthetic^Phantom"
        ds.SeriesDescription = "SYNTHETIC T1 phantom"
        ds.StudyDate, ds.SeriesNumber, ds.InstanceNumber = "20260101", 1, n + 1
        ds.ImageOrientationPatient = [float(x) for x in (*row_dir, *col_dir)]
        ds.ImagePositionPatient = [float(x) for x in (np.asarray(origin_lps) + k * slice_step_mm * normal)]
        ds.PixelSpacing = [float(pixel_spacing[0]), float(pixel_spacing[1])]
        ds.SliceThickness = float(slice_step_mm)
        ds.Rows, ds.Columns = volume.shape[1], volume.shape[0]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
        stored = np.round((volume[:, :, k].T - intercept) / slope).astype(np.int16)
        ds.PixelData = stored.tobytes()
        p = out_dir / f"{n:04d}.dcm"
        ds.save_as(str(p), enforce_file_format=True)
        paths.append(p)
    return paths
