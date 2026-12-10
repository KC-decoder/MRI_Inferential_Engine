# 08 — Operations Guide

## 8.1 Prerequisites

| Requirement | Notes |
|---|---|
| Linux host, NVIDIA GPU(s) | Reference: 2 × RTX PRO 4000 Blackwell, driver 580 (CUDA 13.0) |
| NVIDIA driver supporting CUDA ≥ 12.8 | Blackwell (sm_120) needs PyTorch cu128 wheels |
| Docker + Compose + NVIDIA container runtime | check with `docker info \| grep -i nvidia` |
| `uv` | host development environment |
| Disk | ~11 GB image, ~0.7 GB weights, ~0.1 GB sample data |

`make check` (`scripts/check_environment.sh`) reports GPUs, driver, Docker runtimes, GPU access from containers,
the venv's PyTorch build and port availability. It changes nothing.

## 8.2 Installation and start-up

```bash
make check      # inspect the host (read-only)
make venv       # .venv with torch 2.11 cu128 + locked dependencies
make weights    # TotalSegmentator tasks 850–853 + MONAI BraTS bundle; checksums verified
make data       # public sample data (partial downloads via HTTP range requests)
make build      # platform image; writes .image.env (image ID + source commit for provenance)
make up         # orthanc, ohif, api, worker-totalseg (GPU 0), worker-brats (GPU 1)
make smoke      # end-to-end check
make monitoring # optional: Prometheus + DCGM exporter
make down       # stop everything
```

`make env` (run automatically by `build`/`up`) creates `.env` from `.env.example` with a random Orthanc password.

## 8.3 Services and ports

| Service | Container | Port (host) | Notes |
|---|---|---|---|
| Public gateway | `caddy` | 80, 443 | HTTPS, authentication, upload limit and security headers |
| Orthanc | `orthanc` | 8042 (HTTP, Explorer 2 at `/ui/app/`), 4242 (DICOM) | password in `.env` |
| OHIF | `ohif` | 3030 | proxies `/dicom-web` to Orthanc, injects auth server-side |
| API | `api` | 8100 | `/docs` for OpenAPI |
| TotalSegmentator worker | `worker-totalseg` | — (metrics 9101 inside network) | GPU `TOTALSEG_GPU` |
| BraTS worker | `worker-brats` | — (metrics 9101 inside network) | GPU `BRATS_GPU` |
| Prometheus | `prometheus` (profile `monitoring`) | 9091 | scrapes API, workers, DCGM |
| DCGM exporter | `dcgm-exporter` (profile `monitoring`) | — | GPU utilisation, memory, power |
| Blackbox exporter | `blackbox-exporter` (profile `monitoring`) | — | health probes of every service |
| Grafana | `grafana` (profile `monitoring`) | 3300 | dashboard "MRI Platform — Service Health & Performance"; login `admin` / `GRAFANA_ADMIN_PASSWORD` from `.env` |

Application ports bind to `BIND_ADDR` (default `127.0.0.1`) and must remain private. Only Caddy binds to
`PUBLIC_BIND_ADDR` on ports 80/443. Never set `BIND_ADDR=0.0.0.0` on the public host.

## 8.4 Public HTTPS gateway

Create a dedicated DNS hostname, such as `mri-demo.example.org`, pointing to the host's public address. Forward
TCP 80 and TCP/UDP 443 to the GPU host. Caddy obtains and renews the TLS certificate automatically.

Generate a password hash without writing the plaintext password to Git:

```bash
docker run --rm caddy:2.10.2-alpine \
  caddy hash-password --plaintext 'use-a-long-unique-demo-password'
```

Docker Compose interprets single-dollar sequences in environment values. Escape the generated bcrypt hash by
doubling every `$` before placing it in `.env`. For example, a hash beginning `$2a$14$` must be stored as
`$$2a$$14$$`. Caddy receives the original single-dollar hash inside the container.

Set these values only in the ignored `.env` file:

```dotenv
PUBLIC_HOSTNAME=mri-demo.example.org
CADDY_ACME_EMAIL=operator@example.org
PUBLIC_AUTH_USER=demo
PUBLIC_AUTH_PASSWORD_HASH=$$2a$$14$$...
PUBLIC_UPLOAD_MAX_SIZE=2GB
```

Validate and start the public boundary:

```bash
docker compose --env-file .env --file docker-compose.yml config --quiet
docker compose --env-file .env --file docker-compose.yml up -d caddy
docker compose --env-file .env --file docker-compose.yml ps caddy
```

Caddy denies unauthenticated requests with `401`, blocks `/docs`, `/redoc`, and `/openapi.json`, rejects request
bodies above the configured maximum, and proxies authenticated application traffic to `api:8100`. Orthanc, OHIF,
MLflow, Grafana, Prometheus, databases, object storage and workers are not exposed through the public hostname.

Run the gateway acceptance test from a machine outside the server network:

```bash
PUBLIC_BASE_URL=https://mri-demo.example.org \
PUBLIC_AUTH_USER=demo \
PUBLIC_AUTH_PASSWORD='the-plaintext-demo-password' \
bash scripts/test_public_gateway.sh
```

## 8.5 Configuration

| File | Purpose |
|---|---|
| `.env` | ports, bind address, Orthanc credentials, GPU assignment, log level |
| `configs/models.yaml` | model settings; **bump `config_version` when changing anything that affects outputs** |
| `configs/orthanc.json` | Orthanc + DICOMweb plugin |
| `configs/ohif-config.js`, `configs/ohif-nginx.conf.template` | viewer data source and same-origin proxy |
| `configs/prometheus.yml` | scrape targets |

Environment variables read by services: `DATA_DIR`, `ARTIFACTS_DIR`, `WEIGHTS_DIR`, `TOTALSEG_HOME_DIR`,
`ORTHANC_URL`, `ORTHANC_USER`, `ORTHANC_PASSWORD`, `RECOVERY_INTERVAL_S` (30), `STALE_AFTER_S` (90), `LOG_LEVEL`.

## 8.6 Data locations

| Path | Content | Back up? |
|---|---|---|
| `data/platform.db` | studies, jobs, events, reviews, worker liveness | **yes** |
| `data/studies/` | uploaded NIfTI studies | yes |
| `artifacts/jobs/<job>/` | outputs, provenance, review versions | **yes** |
| Docker volume `orthanc-db` | Orthanc storage (DICOM source + SEG/SR) | **yes** |
| `data/weights/` | model weights (re-downloadable, checksummed) | optional |

## 8.7 Monitoring

* `GET /ready` — database, Orthanc, live workers per model (`models_without_live_worker` must be empty), stale jobs.
* Logs — JSON lines (`docker compose logs`): `model_loaded`, `job_start`, `job_done` (stage timings), `job_error`,
  `recovered`, `hard_timeout`, `http`.
* Prometheus metrics:

| Metric | Source |
|---|---|
| `mri_jobs{status}` | API — jobs per state |
| `mri_api_requests_total{method,path,code}` | API |
| `mri_worker_stage_seconds{model_id,stage}` | worker — histogram per pipeline stage |
| `mri_worker_jobs_total{model_id,outcome}` | worker — ok / invalid / timeout / oom / error / cancelled |
| `mri_worker_gpu_peak_mem_bytes{model_id}` | worker — peak GPU memory of the last job |
| `mri_worker_model_loaded{model_id}` | worker |
| `DCGM_FI_DEV_*` | DCGM exporter — GPU utilisation, framebuffer, temperature, power |
| `mri_workers_live{model_id}` | API — workers with a heartbeat in the last 30 s |
| `mri_dependency_up{dependency}` | API — Orthanc / database reachable |
| `mri_stale_active_jobs` | API — active jobs without heartbeat |
| `probe_success{instance}` | blackbox — health probe result per service endpoint |

Alert rules: `configs/prometheus-alerts.yml` (8 rules; see [learn/L20](learn/L20-monitoring-prometheus-grafana.md)).

## 8.8 Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `docker run --gpus all` fails ("couldn't find libnvidia-ml.so") | Seen in this LXC host; the stack uses `runtime: nvidia` + `NVIDIA_VISIBLE_DEVICES`, which works. CDI (`--device nvidia.com/gpu=N`) also works |
| Orthanc `unhealthy` | healthcheck uses python (image has no curl); check `.env` credentials |
| Job stays `QUEUED` | no live worker for that model: check `/ready` → `models_without_live_worker`, `docker compose ps` |
| Job stuck in an active state | worker died; recovery requeues it after `STALE_AFTER_S` (90 s) |
| A manually `docker kill`ed worker does not restart | Docker ignores restart policies after a manual stop; `docker compose up -d` it |
| BraTS job `INVALID_INPUT` | missing sequence, grids differ, or not 1 mm (see message) |
| OHIF returns 502 on `/dicom-web` after Orthanc was recreated | fixed: the proxy re-resolves `orthanc` via Docker DNS (F-24); if it recurs, `compose up -d --force-recreate ohif` |
| OHIF shows no studies | check `curl localhost:3030/dicom-web/studies`; verify `ORTHANC_BASIC_AUTH` in `.env` |
| Public HTTPS shows another proxy's default certificate or 404 | another gateway (for example Traefik) owns ports 80/443; remove that interception or route the public hostname and raw 80/443 traffic to this Caddy service before TLS acceptance |
| Compose warns that part of the password hash is an unset variable | the bcrypt `$` characters were not escaped; store each one as `$$` in `.env` |
| GPU OOM | lower concurrency (one job per worker already), use `mode: fast`, or check other GPU tenants with `nvidia-smi` |

## 8.9 Upgrading a model or its configuration

1. Change `configs/models.yaml` and bump `config_version` (changes the config hash → new de-duplication key and provenance).
2. `make build up`.
3. Run `make test` (GPU regression) and compare `benchmarks/` results before using new outputs.
