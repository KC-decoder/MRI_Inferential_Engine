"""Security and routing checks for hospital-style DICOM intake."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path, PurePosixPath

from services.ingestion.volume import (
    GeometryError,
    dicom_series_to_volume,
    read_dicom_headers,
)

MAX_ARCHIVE_FILES = 5000
MAX_ARCHIVE_MEMBER_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200


class DicomIntakeError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def extract_dicom_zip(archive: Path, destination: Path) -> list[Path]:
    """Extract a bounded, non-encrypted ZIP without trusting member paths."""
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    names: set[str] = set()

    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise DicomIntakeError("INVALID_ARCHIVE", "uploaded ZIP is not valid") from exc

    with zf:
        members = [info for info in zf.infolist() if not info.is_dir()]
        if len(members) > MAX_ARCHIVE_FILES:
            raise DicomIntakeError(
                "ARCHIVE_LIMIT_EXCEEDED",
                f"archive contains {len(members)} files; maximum is {MAX_ARCHIVE_FILES}",
            )

        total = 0
        for index, info in enumerate(members):
            member = PurePosixPath(info.filename.replace("\\", "/"))
            if member.is_absolute() or ".." in member.parts or not member.name:
                raise DicomIntakeError("UNSAFE_ARCHIVE_PATH", info.filename)
            if info.flag_bits & 0x1:
                raise DicomIntakeError("ENCRYPTED_ARCHIVE", info.filename)
            if info.file_size > MAX_ARCHIVE_MEMBER_BYTES:
                raise DicomIntakeError("ARCHIVE_LIMIT_EXCEEDED", f"member too large: {member.name}")
            total += info.file_size
            if total > MAX_ARCHIVE_TOTAL_BYTES:
                raise DicomIntakeError("ARCHIVE_LIMIT_EXCEEDED", "archive expands beyond 4 GiB")
            ratio = info.file_size / max(info.compress_size, 1)
            if info.file_size > 1024 * 1024 and ratio > MAX_COMPRESSION_RATIO:
                raise DicomIntakeError("SUSPICIOUS_COMPRESSION", member.name)
            normalized = member.name.casefold()
            if normalized in names:
                raise DicomIntakeError("DUPLICATE_ARCHIVE_MEMBER", member.name)
            names.add(normalized)

            target = destination / f"{index:06d}_{member.name}"
            written = 0
            with zf.open(info) as source, target.open("xb") as output:
                while chunk := source.read(1024 * 1024):
                    written += len(chunk)
                    if written > info.file_size or written > MAX_ARCHIVE_MEMBER_BYTES:
                        raise DicomIntakeError("ARCHIVE_LIMIT_EXCEEDED", member.name)
                    output.write(chunk)
            extracted.append(target)
    return extracted


def inspect_dicom_study(paths: list[Path]) -> dict:
    """Validate study identity and classify series for 3D TotalSegmentator MRI."""
    headers = read_dicom_headers(paths)
    if not headers:
        raise DicomIntakeError("NO_DICOM", "no readable DICOM instances in upload")
    if len(headers) != len(paths):
        raise DicomIntakeError(
            "UNREADABLE_DICOM",
            f"{len(paths) - len(headers)} uploaded files are not readable DICOM instances",
        )

    patient_ids = {str(getattr(ds, "PatientID", "")) for _, ds in headers}
    study_uids = {str(getattr(ds, "StudyInstanceUID", "")) for _, ds in headers}
    if len(patient_ids) != 1:
        raise DicomIntakeError("MULTIPLE_PATIENTS", "upload contains more than one PatientID")
    if "" in study_uids or len(study_uids) != 1:
        raise DicomIntakeError("MULTIPLE_STUDIES", "upload must contain exactly one StudyInstanceUID")

    sop_uids = [str(getattr(ds, "SOPInstanceUID", "")) for _, ds in headers]
    if "" in sop_uids:
        raise DicomIntakeError("MISSING_SOP_UID", "an instance has no SOPInstanceUID")
    if len(set(sop_uids)) != len(sop_uids):
        raise DicomIntakeError("DUPLICATE_SOP_UID", "upload contains duplicate SOPInstanceUID values")

    groups: dict[str, list] = {}
    for path, ds in headers:
        series_uid = str(getattr(ds, "SeriesInstanceUID", ""))
        if not series_uid:
            raise DicomIntakeError("MISSING_SERIES_UID", Path(path).name)
        groups.setdefault(series_uid, []).append((path, ds))

    series = []
    for series_uid, instances in groups.items():
        ds = instances[0][1]
        modality = str(getattr(ds, "Modality", ""))
        description = str(getattr(ds, "SeriesDescription", ""))
        protocol = str(getattr(ds, "ProtocolName", ""))
        image_type = [str(value) for value in getattr(ds, "ImageType", [])]
        tokens = {value.upper() for value in image_type}
        text = f"{description} {protocol}".upper()
        reasons = []
        if modality != "MR":
            reasons.append("modality_is_not_mr")
        if "LOCALIZER" in tokens or "SCOUT" in text or "LOCALIZER" in text:
            reasons.append("localizer_or_scout")
        if "DERIVED" in tokens or "SECONDARY" in tokens:
            reasons.append("derived_or_secondary")
        if len(instances) < 8:
            reasons.append("fewer_than_8_instances")

        geometry = None
        try:
            volume = dicom_series_to_volume(instances, name="image")
            geometry = {
                "shape": list(volume.data.shape),
                "spacing": list(volume.spacing),
                "axcodes": volume.axcodes,
            }
        except GeometryError as exc:
            reasons.append(f"invalid_3d_geometry: {exc}")

        series.append({
            "series_uid": series_uid,
            "modality": modality,
            "description": description,
            "protocol_name": protocol,
            "image_type": image_type,
            "frame_of_reference_uid": str(getattr(ds, "FrameOfReferenceUID", "")),
            "n_instances": len(instances),
            "eligible_for_totalseg": not reasons,
            "exclusion_reasons": reasons,
            **(geometry or {}),
        })

    eligible = [item for item in series if item["eligible_for_totalseg"]]
    selected = max(eligible, key=lambda item: item["n_instances"], default=None)
    for item in series:
        item["selected_for_totalseg"] = bool(selected and item["series_uid"] == selected["series_uid"])

    return {
        "patient_id": patient_ids.pop(),
        "study_uid": study_uids.pop(),
        "instance_count": len(headers),
        "series": series,
        "selected_series_uid": selected["series_uid"] if selected else None,
    }
