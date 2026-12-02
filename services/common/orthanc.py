"""Minimal Orthanc REST client (uses the core REST API + DICOMweb plugin)."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import requests


class Orthanc:
    def __init__(self, url=None, user=None, password=None, timeout=120):
        self.url = (url or os.environ.get("ORTHANC_URL", "http://localhost:8042")).rstrip("/")
        u = user or os.environ.get("ORTHANC_USER")
        p = password or os.environ.get("ORTHANC_PASSWORD")
        self.s = requests.Session()
        if u:
            self.s.auth = (u, p)
        self.timeout = timeout

    def _get(self, path, **kw):
        r = self.s.get(self.url + path, timeout=self.timeout, **kw)
        r.raise_for_status()
        return r

    def alive(self) -> bool:
        try:
            return self._get("/system").ok
        except Exception:
            return False

    def upload_instance(self, data: bytes) -> dict:
        r = self.s.post(self.url + "/instances", data=data, timeout=self.timeout,
                        headers={"Content-Type": "application/dicom"})
        r.raise_for_status()
        return r.json()

    def upload_files(self, paths) -> list[dict]:
        return [self.upload_instance(Path(p).read_bytes()) for p in paths]

    def lookup_series(self, series_uid: str) -> str | None:
        r = self.s.post(self.url + "/tools/lookup", data=series_uid, timeout=self.timeout)
        r.raise_for_status()
        for x in r.json():
            if x["Type"] == "Series":
                return x["ID"]
        return None

    def study(self, orthanc_id):
        return self._get(f"/studies/{orthanc_id}").json()

    def series(self, orthanc_id):
        return self._get(f"/series/{orthanc_id}").json()

    def download_series(self, orthanc_series_id: str, dest: Path) -> list[Path]:
        """Fetch all instances of a series (raw DICOM files) into dest."""
        dest.mkdir(parents=True, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(self._get(f"/series/{orthanc_series_id}/archive").content))
        out = []
        for i, n in enumerate(sorted(x for x in z.namelist() if not x.endswith("/"))):
            p = dest / f"{i:05d}.dcm"
            p.write_bytes(z.read(n))
            out.append(p)
        return out

    def stow(self, paths) -> dict:
        """STOW-RS through the DICOMweb plugin (multipart/related)."""
        boundary = "mriplatformboundary"
        body = io.BytesIO()
        for p in paths:
            body.write(f"--{boundary}\r\nContent-Type: application/dicom\r\n\r\n".encode())
            body.write(Path(p).read_bytes())
            body.write(b"\r\n")
        body.write(f"--{boundary}--\r\n".encode())
        r = self.s.post(self.url + "/dicom-web/studies", data=body.getvalue(), timeout=self.timeout,
                        headers={"Content-Type": f'multipart/related; type="application/dicom"; boundary={boundary}',
                                 "Accept": "application/dicom+json"})
        r.raise_for_status()
        return r.json() if r.content else {}
