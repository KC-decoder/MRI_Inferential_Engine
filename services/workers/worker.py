"""GPU worker: owns one persistently loaded model on one GPU and drains its queue.

    python -m services.workers.worker --model totalsegmentator_mri --device cuda:0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np

from models.base import GPUOutOfMemory, ModelError
from models.registry import config_hash, create_model, load_config
from models.releases import load_release_config, model_release
from services.common import db
from services.common.logging_setup import setup_logging
from services.common.mlflow_tracking import log_completed_inference
from services.common.orthanc import Orthanc
from services.common.provenance import environment, gpu_info, now_iso
from services.ingestion.volume import (GeometryError, InputValidationError, Study, dicom_series_to_volume, load_nifti,
                                       sha256_array, sha256_file)
from services.measurements.measure import MEASUREMENT_ALGORITHM_VERSION

log = logging.getLogger("worker")
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "artifacts")) / "jobs"


class Cancelled(Exception):
    pass


class JobTimeout(Exception):
    pass


def enqueue_validation_safely(connection, job_id):
    """Best-effort validation enqueue that cannot invalidate inference."""
    try:
        validation_job, duplicate = db.enqueue_validation_for_inference(
            connection,
            job_id,
        )
    except Exception as exc:  # inference is already complete
        log.exception(json.dumps({
            "event": "validation_enqueue_failed",
            "job_id": job_id,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
        }))
        try:
            db.event(
                connection,
                job_id,
                "REVIEW_REQUIRED",
                f"validation enqueue failed: {type(exc).__name__}",
            )
        except Exception:  # preserve successful inference even if audit fails
            log.exception(json.dumps({
                "event": "validation_enqueue_audit_failed",
                "job_id": job_id,
            }))
        return None

    if validation_job is not None:
        log.info(json.dumps({
            "event": "validation_enqueued",
            "job_id": job_id,
            "validation_job_id": validation_job["validation_job_id"],
            "duplicate": duplicate,
        }))
    return validation_job


try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server

    M_STAGE = Histogram("mri_worker_stage_seconds", "Stage duration", ["model_id", "stage"],
                        buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320))
    M_JOBS = Counter("mri_worker_jobs_total", "Jobs processed", ["model_id", "outcome"])
    M_GPU = Gauge("mri_worker_gpu_peak_mem_bytes", "Peak GPU memory of last job", ["model_id"])
    M_UP = Gauge("mri_worker_model_loaded", "Model loaded", ["model_id"])
except ImportError:  # pragma: no cover
    start_http_server = None


class Worker:
    def __init__(self, model_id: str, device: str, poll_s: float = 1.0):
        self.model_id = model_id
        self.device = device
        self.poll_s = poll_s
        self.cfg = load_config()
        self.mcfg = self.cfg["models"][model_id]
        self.release_cfg = load_release_config()
        self.release = model_release(model_id, self.release_cfg)
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{model_id}"
        self.c = db.connect()
        self.orthanc = Orthanc()
        self.current = None
        self._stop = threading.Event()

    # -------------------------------------------------------------- lifecycle
    def start(self):
        t0 = time.perf_counter()
        self.model = create_model(self.model_id, self.cfg)
        self.model.load(self.device)
        load_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        self.model.warmup()
        warm_s = time.perf_counter() - t1
        self.weights = self.model.weight_checksums()
        self.describe = self.model.describe()
        self.gpu = gpu_info(self.device)
        log.info(json.dumps({
            "event": "model_loaded",
            "model_id": self.model_id,
            "release_id": self.release["release_id"],
            "device": self.device,
            "load_s": round(load_s, 3),
            "warmup_s": round(warm_s, 3),
            "gpu": self.gpu.get("name"),
        }))
        if start_http_server:
            M_UP.labels(self.model_id).set(1)
        db.worker_seen(self.c, self.worker_id, self.model_id, self.device,
                       {"gpu": self.gpu, "weights": self.weights, "load_s": load_s, "warmup_s": warm_s}, started=True)
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()

    def _heartbeat_loop(self):
        c = db.connect()
        while not self._stop.is_set():
            db.worker_seen(c, self.worker_id, self.model_id)
            cur = self.current
            if cur is not None:
                db.heartbeat(c, cur["job_id"])
                to = cur.get("timeout_s")
                if to and time.time() - cur["t0"] > to + 30:
                    # hard watchdog: a stage is stuck past its timeout; kill the process so the
                    # supervisor restarts it and stale-job recovery requeues/fails the job.
                    db.transition(c, cur["job_id"], "FAILED", "hard timeout; worker restarting",
                                  error={"code": "TIMEOUT", "message": f"exceeded {to}s"})
                    log.error(json.dumps({"event": "hard_timeout", "job_id": cur["job_id"]}))
                    os._exit(3)
            time.sleep(5)

    def run_forever(self):
        while not self._stop.is_set():
            for jid, new in db.recover_stale(self.c, model_id=self.model_id):
                log.warning(json.dumps({"event": "recovered", "job_id": jid, "new_status": new}))
            job = db.claim_job(self.c, self.model_id, self.worker_id)
            if job is None:
                time.sleep(self.poll_s)
                continue
            self.process(job)

    # -------------------------------------------------------------- helpers
    def _check(self, job_id):
        j = db.get_job(self.c, job_id)
        if j["cancel_requested"]:
            raise Cancelled()
        if self.current and self.current.get("timeout_s") and time.time() - self.current["t0"] > self.current["timeout_s"]:
            raise JobTimeout()

    def _stage(self, job_id, status, timings, name, fn, *a):
        self._check(job_id)
        if status:
            db.transition(self.c, job_id, status)
        t = time.perf_counter()
        out = fn(*a)
        timings[name] = time.perf_counter() - t
        if start_http_server:
            M_STAGE.labels(self.model_id, name).observe(timings[name])
        return out

    def load_study(self, job, tmp: Path) -> tuple[Study, dict]:
        st = db.get_study(self.c, job["study_id"])
        if st is None:
            raise InputValidationError(f"study {job['study_id']} not found")
        params = job["params"]
        vols, refs = {}, {"study_id": st["study_id"], "study_uid": st["study_uid"], "series": []}
        if st["source_format"] == "nifti":
            for s in st["series"]:
                v = load_nifti(s["path"], name=s["sequence"])
                if v.source_hashes[Path(s["path"]).name] != s["sha256"]:
                    raise InputValidationError(f"input file hash mismatch for {s['path']}")
                vols[s["sequence"]] = v
                refs["series"].append({"sequence": s["sequence"], "path": s["path"], "sha256": s["sha256"]})
        else:
            want = params.get("series_uids")
            smap = params.get("sequence_map") or {}
            series = [s for s in st["series"] if (not want or s["series_uid"] in want) and s.get("modality") == "MR"]
            if not want and self.model_id == "totalsegmentator_mri":
                series = series[:1]
            if not series:
                raise InputValidationError("no matching MR series in study")
            for s in series:
                files = self.orthanc.download_series(s["orthanc_series_id"], tmp / s["series_uid"])
                v = dicom_series_to_volume([str(f) for f in files], name=smap.get(s["series_uid"]))
                name = smap.get(s["series_uid"]) or (v.name if self.model_id != "totalsegmentator_mri" else "image")
                v.name = name
                vols[name] = v
                refs["series"].append({"sequence": name, "series_uid": s["series_uid"],
                                       "orthanc_series_id": s["orthanc_series_id"], "n_instances": len(files),
                                       "instance_sha256": hashlib.sha256("".join(sorted(v.source_hashes.values())).encode()).hexdigest()})
        return Study(st["study_id"], vols, study_uid=st["study_uid"], source_format=st["source_format"]), refs

    # -------------------------------------------------------------- job
    def process(self, job):
        import torch

        job_id = job["job_id"]
        self.current = {"job_id": job_id, "t0": time.time(), "timeout_s": job["timeout_s"]}
        out_dir = ARTIFACTS / job_id
        if out_dir.exists():
            shutil.rmtree(out_dir)  # partial output from a previous (crashed) attempt
        out_dir.mkdir(parents=True)
        timings, started = {}, time.time()
        log.info(json.dumps({"event": "job_start", "job_id": job_id, "model_id": self.model_id, "attempt": job["attempts"]}))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(torch.device(self.device))
        try:
            with tempfile.TemporaryDirectory(prefix="mri_job_") as tmp:
                study, refs = self._stage(job_id, None, timings, "load_study", self.load_study, job, Path(tmp))
                warnings = self._stage(job_id, None, timings, "validate", self.model.validate_input, study)
                x = self._stage(job_id, "PREPROCESSING", timings, "preprocess", self.model.preprocess, study)
                y = self._stage(job_id, "INFERENCING", timings, "inference", self._infer, x)
                seg = self._stage(job_id, "POSTPROCESSING", timings, "postprocess", self.model.postprocess, y)
                rows = self._stage(job_id, "MEASURING", timings, "measure", self.model.measure, seg)
                result = self._stage(job_id, "EXPORTING", timings, "export", self._export, job, study, seg, rows, out_dir)
            timings["end_to_end"] = time.time() - started
            peak = torch.cuda.max_memory_allocated(torch.device(self.device)) if torch.cuda.is_available() else 0
            prov = self._provenance(
                job,
                refs,
                seg,
                result,
                timings,
                peak,
                started,
                warnings,
            )

            provenance_path = out_dir / "provenance.json"
            provenance_path.write_text(
                json.dumps(prov, indent=2, default=str)
            )

            tracking_receipt = log_completed_inference(
                prov,
                out_dir,
            )
            prov["experiment_tracking"] = tracking_receipt

            provenance_path.write_text(
                json.dumps(prov, indent=2, default=str)
            )
            result["provenance"] = str(provenance_path)
            result["provenance_sha256"] = sha256_file(
                provenance_path
            )
            db.transition(self.c, job_id, "REVIEW_REQUIRED", "inference complete", result=result, provenance=prov,
                          warnings=warnings)
            db.add_review(self.c, job["study_id"], job_id, "PENDING_REVIEW", reviewer="system",
                          comment="model output awaiting human review",
                          segmentation_path=result["nifti"], segmentation_sha256=result["segmentation_sha256"])
            enqueue_validation_safely(self.c, job_id)
            if start_http_server:
                M_JOBS.labels(self.model_id, "ok").inc()
                M_GPU.labels(self.model_id).set(peak)
            log.info(json.dumps({"event": "job_done", "job_id": job_id, "timings": {k: round(v, 3) for k, v in timings.items()}}))
        except Cancelled:
            db.transition(self.c, job_id, "CANCELLED", "cancelled by request")
            self._outcome("cancelled")
        except (InputValidationError, GeometryError) as e:
            db.transition(self.c, job_id, "FAILED", str(e), error={"code": "INVALID_INPUT", "message": str(e)})
            self._outcome("invalid")
        except JobTimeout:
            db.transition(self.c, job_id, "FAILED", "timeout", error={"code": "TIMEOUT", "message": f"exceeded {job['timeout_s']}s"})
            self._outcome("timeout")
        except GPUOutOfMemory as e:
            self._retry_or_fail(job, {"code": "GPU_OOM", "message": str(e)[:2000]})
            self._outcome("oom")
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "code", "INTERNAL") if isinstance(e, ModelError) else "INTERNAL"
            self._retry_or_fail(job, {"code": code, "message": str(e)[:2000], "traceback": traceback.format_exc()[-4000:]})
            self._outcome("error")
        finally:
            self.current = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _outcome(self, o):
        if start_http_server:
            M_JOBS.labels(self.model_id, o).inc()

    def _retry_or_fail(self, job, err):
        j = db.get_job(self.c, job["job_id"])
        if j["attempts"] < j["max_attempts"] and not j["cancel_requested"]:
            db.transition(self.c, job["job_id"], "QUEUED", f"retry after {err['code']}", error=err, worker_id=None)
        else:
            db.transition(self.c, job["job_id"], "FAILED", err["message"][:500], error=err)
        log.error(json.dumps({"event": "job_error", "job_id": job["job_id"], **{k: v for k, v in err.items() if k != 'traceback'}}))

    def _infer(self, x):
        import torch

        try:
            y = self.model.infer(x)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise GPUOutOfMemory(str(e)) from e
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return y

    def _export(self, job, study, seg, rows, out_dir: Path) -> dict:
        res = self.model.export(seg, out_dir)
        res["segmentation_sha256"] = sha256_array(seg.labelmap)
        res["segmentation_file_sha256"] = sha256_file(res["nifti"])
        version = f"{self.describe.get('totalsegmentator_version') or self.describe.get('bundle_version')}+cfg{config_hash(self.model_id, self.cfg)}"
        for r in rows:
            r.update({"study_id": study.study_id, "job_id": job["job_id"], "model": self.model_id,
                      "model_version": version, "review_status": "PENDING_REVIEW"})
        measurements_path = out_dir / "measurements.json"
        measurements_path.write_text(
            json.dumps(rows, indent=2, default=float)
        )
        res["measurements"] = str(measurements_path)
        res["measurements_sha256"] = sha256_file(measurements_path)
        res["label_names"] = {str(k): v for k, v in seg.label_names.items()}
        ref = seg.reference
        if ref.slice_files and job["params"].get("export_dicom_seg", True):
            from services.dicom_export.seg import labelmap_to_dicom_seg
            from services.dicom_export.sr import measurements_to_sr

            info = labelmap_to_dicom_seg(seg.labelmap, seg.label_names, ref.slice_files, out_dir / "seg.dcm",
                                         algorithm_name=self.model_id, algorithm_version=version[:64],
                                         series_description=f"AI {self.model_id}"[:64])
            res["dicom_seg"] = info
            res["dicom_seg_sha256"] = sha256_file(
                out_dir / "seg.dcm"
            )
            try:
                sr = measurements_to_sr(out_dir / "seg.dcm", ref.slice_files, rows, out_dir / "sr.dcm", self.model_id, version)
                res["dicom_sr"] = sr
                res["dicom_sr_sha256"] = sha256_file(
                    out_dir / "sr.dcm"
                )
            except Exception as e:  # SR is best effort; SEG is the primary artifact
                res["dicom_sr_error"] = str(e)[:500]
            if job["params"].get("push_to_orthanc", True):
                files = [out_dir / "seg.dcm"] + ([out_dir / "sr.dcm"] if "dicom_sr" in res else [])
                res["orthanc_upload"] = [self.orthanc.upload_instance(f.read_bytes()) for f in files]
        return res

    def _provenance(self, job, refs, seg, result, timings, peak, started, warnings):
        return {
            "job_id": job["job_id"],"model_id": self.model_id, "attempt": job["attempts"], "worker_id": self.worker_id,
            "inputs": refs, "model": self.describe, "model_weights_sha256": self.weights,"model_release": self.release,
            "model_config": self.mcfg, "model_config_hash": config_hash(self.model_id, self.cfg),
            "config_version": self.cfg["config_version"], "adapter_version": self.model.adapter_version,
            "job_params": job["params"], "output_geometry": {"shape": list(seg.labelmap.shape),
                                                             "affine": np.round(seg.affine, 6).tolist()},
            "segmentation_sha256": result["segmentation_sha256"],
            "output_artifacts_sha256": {
                key: result[key]
                for key in (
                    "segmentation_file_sha256",
                    "measurements_sha256",
                    "dicom_seg_sha256",
                    "dicom_sr_sha256",
                )
                if key in result
            },
            "measurement_algorithm_version": MEASUREMENT_ALGORITHM_VERSION,
            "environment": environment(), "gpu": self.gpu, "device": self.device,
            "peak_gpu_mem_bytes": int(peak), "timings_s": {k: round(v, 4) for k, v in timings.items()},
            "started_at": now_iso(started), "finished_at": now_iso(), "warnings": warnings,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--metrics-port", type=int, default=int(os.environ.get("WORKER_METRICS_PORT", "0")))
    a = ap.parse_args()
    setup_logging()
    cfg = load_config()
    w = Worker(a.model, a.device or cfg["models"][a.model].get("device", "cuda:0"))
    if a.metrics_port and start_http_server:
        start_http_server(a.metrics_port)
    w.start()
    w.run_forever()


if __name__ == "__main__":
    sys.exit(main())
