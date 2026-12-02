"""DICOM SR (TID 1500 Measurement Report) with per-segment volumes referencing a DICOM SEG."""
from __future__ import annotations

from pathlib import Path

import highdicom as hd
import pydicom
from highdicom.sr import CodedConcept
from pydicom.sr.codedict import codes

VOLUME = CodedConcept("118565006", "SCT", "Volume")
ML = CodedConcept("ml", "UCUM", "milliliter")
VOXELS = CodedConcept("{voxels}", "UCUM", "voxels")
IMAGING_PROC = CodedConcept("363679005", "SCT", "Imaging")


def measurements_to_sr(seg_path, source_files, rows, out_path, algorithm_name, algorithm_version,
                       series_number=901) -> dict:
    seg = hd.seg.segread(str(seg_path))
    by_label = {}
    for n in seg.segment_numbers:
        by_label[seg.get_segment_description(n).SegmentLabel] = n
    obs = hd.sr.ObservationContext(observer_device_context=hd.sr.ObserverContext(
        observer_type=codes.DCM.Device,
        observer_identifying_attributes=hd.sr.DeviceObserverIdentifyingAttributes(
            uid=hd.UID(), name=algorithm_name[:64], model_name=algorithm_version[:64])))
    groups = []
    for r in rows:
        n = by_label.get(str(r["structure"])[:64])
        if n is None or not r.get("voxel_count"):
            continue
        ref = hd.sr.ReferencedSegment.from_segmentation(seg, segment_number=n)
        groups.append(hd.sr.VolumetricROIMeasurementsAndQualitativeEvaluations(
            tracking_identifier=hd.sr.TrackingIdentifier(uid=hd.UID(), identifier=f"{r['structure']}"[:64]),
            referenced_segment=ref,
            finding_type=CodedConcept("91723000", "SCT", "Anatomical structure"),
            algorithm_id=hd.sr.AlgorithmIdentification(name=algorithm_name[:64], version=algorithm_version[:64]),
            measurements=[hd.sr.Measurement(name=VOLUME, value=round(float(r["volume_ml"]), 4), unit=ML)]))
    if not groups:
        raise ValueError("no measurements matched SEG segments")
    report = hd.sr.MeasurementReport(observation_context=obs, procedure_reported=IMAGING_PROC, imaging_measurements=groups)
    evidence = [pydicom.dcmread(str(seg_path))] + [pydicom.dcmread(f) for f in source_files]
    sr = hd.sr.Comprehensive3DSR(evidence=evidence, content=report, series_instance_uid=hd.UID(),
                                 series_number=series_number, sop_instance_uid=hd.UID(), instance_number=1,
                                 manufacturer="mri-inference-platform", series_description=f"AI volumes {algorithm_name}"[:64])
    out_path = Path(out_path)
    sr.save_as(str(out_path))
    return {"path": str(out_path), "sop_instance_uid": str(sr.SOPInstanceUID), "n_measurements": len(groups)}
