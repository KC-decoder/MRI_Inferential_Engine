"""DICOM SEG export (highdicom) for label maps on a DICOM-derived grid.

The label map must be on the grid of a Volume created by
`dicom_series_to_volume`, whose k-index order matches `slice_files`.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import highdicom as hd
import numpy as np
import pydicom
from highdicom.sr.coding import CodedConcept
from pydicom.sr.codedict import codes

SOFTWARE = "mri-inference-platform"


@lru_cache(maxsize=1)
def _snomed_map() -> dict:
    # copied verbatim from TotalSegmentator 2.18.0 resources (Apache-2.0)
    p = Path(__file__).resolve().parents[2] / "configs" / "totalsegmentator_snomed_mapping.csv"
    try:
        with open(p) as f:
            return {r["Structure"]: r for r in csv.DictReader(f)}
    except Exception:
        return {}


BRATS_CODES = {
    "tumor_core_non_enhancing": ("SCT", "108369006", "Neoplasm"),
    "peritumoral_edema": ("SCT", "79654002", "Edema"),
    "enhancing_tumor": ("SCT", "108369006", "Neoplasm"),
}


def _codes_for(name: str):
    r = _snomed_map().get(name)
    if r:
        cat = CodedConcept(r["SegmentedPropertyCategoryCodeSequence.CodeValue"], r["SegmentedPropertyCategoryCodeSequence.CodingSchemeDesignator"], r["SegmentedPropertyCategoryCodeSequence.CodeMeaning"])
        typ = CodedConcept(r["SegmentedPropertyTypeCodeSequence.CodeValue"], r["SegmentedPropertyTypeCodeSequence.CodingSchemeDesignator"], r["SegmentedPropertyTypeCodeSequence.CodeMeaning"])
        rgb = tuple(int(x) for x in r["DicomRGBColor"].split(",")) if r.get("DicomRGBColor") else None
        mod = None
        if r.get("SegmentedPropertyTypeModifierCodeSequence.CodeValue"):
            mod = CodedConcept(r["SegmentedPropertyTypeModifierCodeSequence.CodeValue"], r["SegmentedPropertyTypeModifierCodeSequence.CodingSchemeDesignator"], r["SegmentedPropertyTypeModifierCodeSequence.CodeMeaning"])
        return cat, typ, rgb, mod
    if name in BRATS_CODES:
        s, v, m = BRATS_CODES[name]
        return codes.SCT.MorphologicallyAbnormalStructure, CodedConcept(v, s, m), None, None
    return codes.SCT.Tissue, codes.SCT.Tissue, None, None


def _cielab(rgb):
    if rgb is None:
        return None
    try:
        from highdicom.color import CIELabColor

        return CIELabColor.from_rgb(*rgb) if hasattr(CIELabColor, "from_rgb") else None
    except Exception:
        return None


def labelmap_to_dicom_seg(labelmap: np.ndarray, label_names: dict[int, str], slice_files: list[str], out_path,
                          algorithm_name: str, algorithm_version: str, series_description: str = "AI segmentation",
                          series_number: int = 900, manufacturer: str = SOFTWARE,
                          algorithm_type: str = "AUTOMATIC") -> dict:
    """labelmap: (i=col, j=row, k=slice) aligned with `slice_files` order."""
    sources = [pydicom.dcmread(f) for f in slice_files]
    if labelmap.shape != (sources[0].Columns, sources[0].Rows, len(sources)):
        raise ValueError(f"label map {labelmap.shape} does not match DICOM grid {(sources[0].Columns, sources[0].Rows, len(sources))}")
    frames = np.transpose(labelmap, (2, 1, 0))  # -> (slice, rows, cols)
    present = [int(l) for l in sorted(set(np.unique(frames).tolist()) - {0}) if int(l) in label_names]
    if not present:
        raise ValueError("empty segmentation; nothing to export")
    # renumber present labels to 1..N (DICOM segment numbers must be contiguous)
    remap = np.zeros(int(frames.max()) + 1, dtype=np.uint16)
    descs = []
    algo = hd.AlgorithmIdentificationSequence(name=algorithm_name, version=algorithm_version,
                                              family=codes.cid7162.ArtificialIntelligence)
    for n, lab in enumerate(present, start=1):
        remap[lab] = n
        name = label_names[lab]
        cat, typ, rgb, mod = _codes_for(name)
        kw = {}
        lab_color = _cielab(rgb)
        if lab_color is not None:
            kw["display_color"] = lab_color
        descs.append(hd.seg.SegmentDescription(
            segment_number=n, segment_label=name[:64], segmented_property_category=cat,
            segmented_property_type=typ, algorithm_type=hd.seg.SegmentAlgorithmTypeValues[algorithm_type],
            algorithm_identification=algo, tracking_uid=hd.UID(), tracking_id=f"{algorithm_name}:{name}"[:64], **kw))
    arr = remap[frames]
    seg = hd.seg.Segmentation(
        source_images=sources, pixel_array=arr, segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
        segment_descriptions=descs, series_instance_uid=hd.UID(), series_number=series_number,
        sop_instance_uid=hd.UID(), instance_number=1, manufacturer=manufacturer,
        manufacturer_model_name=algorithm_name[:64], software_versions=algorithm_version[:64],
        device_serial_number="0", series_description=series_description[:64], omit_empty_frames=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seg.save_as(str(out_path))
    return {"path": str(out_path), "sop_instance_uid": str(seg.SOPInstanceUID),
            "series_instance_uid": str(seg.SeriesInstanceUID), "n_segments": len(present),
            "segment_map": {n: label_names[l] for n, l in enumerate(present, start=1)}}
