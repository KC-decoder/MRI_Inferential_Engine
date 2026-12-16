#!/usr/bin/env python3
"""Shared, dependency-light BraTS 2023 governance helpers."""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath

ROOT = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
SUBJECT_RE = re.compile(r"BraTS-GLI-\d{5}-\d{3}")
MODALITIES = ("t1n", "t1c", "t2w", "t2f", "seg")
FILE_RE = re.compile(
    rf"^{ROOT}/(?P<subject>BraTS-GLI-\d{{5}}-\d{{3}})/"
    rf"(?P=subject)-(?P<modality>{'|'.join(MODALITIES)})\.nii\.gz$"
)
HISTORY_COLUMNS = ("BraTS2021", "BraTS2020", "BraTS2019", "BraTS2018", "BraTS2017")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_members(archive: Path) -> dict[str, dict[str, zipfile.ZipInfo]]:
    """Return validated subject/modality members; reject ambiguous archives."""
    subjects: dict[str, dict[str, zipfile.ZipInfo]] = {}
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise ValueError(f"unsafe archive member: {name!r}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"symbolic link is not allowed: {name!r}")
            if info.is_dir():
                continue
            match = FILE_RE.fullmatch(name)
            if not match:
                raise ValueError(f"unexpected archive member: {name!r}")
            subject = match.group("subject")
            modality = match.group("modality")
            bucket = subjects.setdefault(subject, {})
            if modality in bucket:
                raise ValueError(f"duplicate {subject}/{modality}")
            bucket[modality] = info
    invalid = {s: sorted(set(MODALITIES) - set(files)) for s, files in subjects.items() if set(files) != set(MODALITIES)}
    if invalid:
        raise ValueError(f"subjects with incomplete modality sets: {invalid}")
    return subjects


def _column_number(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference).group(0)
    value = 0
    for char in letters:
        value = value * 26 + ord(char) - 64
    return value - 1


def read_mapping(path: Path) -> dict[str, dict[str, str | None]]:
    """Read the supplied XLSX with only the Python standard library."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = ["".join(node.itertext()) for node in root.findall("m:si", ns)]
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
    rows: list[list[str | None]] = []
    for row in sheet.findall(".//m:sheetData/m:row", ns):
        values: list[str | None] = []
        for cell in row.findall("m:c", ns):
            index = _column_number(cell.attrib["r"])
            while len(values) <= index:
                values.append(None)
            kind = cell.attrib.get("t")
            if kind == "inlineStr":
                node = cell.find("m:is", ns)
                value = "".join(node.itertext()) if node is not None else ""
            else:
                node = cell.find("m:v", ns)
                value = node.text if node is not None else None
                if value is not None and kind == "s":
                    value = shared[int(value)]
            values[index] = value
        rows.append(values)
    headers = [str(v).strip() if v is not None else "" for v in rows[0]]
    records: dict[str, dict[str, str | None]] = {}
    for values in rows[1:]:
        padded = values + [None] * (len(headers) - len(values))
        row = {headers[i]: padded[i] for i in range(len(headers)) if headers[i]}
        subject = str(row.get("BraTS2023") or "").strip()
        if not SUBJECT_RE.fullmatch(subject):
            continue
        if subject in records:
            raise ValueError(f"duplicate mapping row: {subject}")
        site_raw = row.get("Site No (represents the originating institution)")
        site = str(site_raw).strip()
        if site.endswith(".0"):
            site = site[:-2]
        record = {
            "site_id": site,
            "cohort": _clean(row.get("Cohort Name (if publicly available)")),
            "local_id": _clean(row.get("Local ID ")),
        }
        record["historical_lineage"] = {key: _clean(row.get(key)) for key in HISTORY_COLUMNS}
        records[subject] = record
    return records


def _clean(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or text.upper() == "N/A" else text
