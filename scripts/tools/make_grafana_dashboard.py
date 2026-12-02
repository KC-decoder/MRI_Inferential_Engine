"""Generate configs/grafana/dashboards/mri-platform.json (provisioned into Grafana).

Run: python scripts/tools/make_grafana_dashboard.py
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
UPDOWN = [{"type": "value", "options": {"0": {"text": "DOWN", "color": "red"}, "1": {"text": "UP", "color": "green"}}}]
_id = 0


def nid():
    global _id
    _id += 1
    return _id


def row(title, y):
    return {"type": "row", "title": title, "id": nid(), "collapsed": False, "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}}


def stat(title, expr, legend, x, y, w=8, h=5, mappings=None, thresholds=None, unit=None, desc=""):
    fc = {"defaults": {"mappings": mappings or [], "unit": unit or "none",
                       "thresholds": {"mode": "absolute", "steps": thresholds or [{"color": "green", "value": None}]},
                       "color": {"mode": "thresholds"}}, "overrides": []}
    return {"type": "stat", "title": title, "description": desc, "id": nid(), "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y}, "fieldConfig": fc,
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": "background", "graphMode": "none", "textMode": "value_and_name",
                        "orientation": "auto", "justifyMode": "auto"},
            "targets": [{"refId": "A", "datasource": DS, "expr": expr, "legendFormat": legend, "instant": True}]}


def ts(title, targets, x, y, w=12, h=8, unit=None, desc=""):
    return {"type": "timeseries", "title": title, "description": desc, "id": nid(), "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "fieldConfig": {"defaults": {"unit": unit or "none", "custom": {"lineWidth": 2, "fillOpacity": 10}},
                            "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
            "targets": [{"refId": chr(65 + i), "datasource": DS, "expr": e, "legendFormat": l}
                        for i, (e, l) in enumerate(targets)]}


RED0 = [{"color": "red", "value": None}, {"color": "green", "value": 1}]
panels = [
    row("Service health (black-box probes + scrape status)", 0),
    stat("Health probes", "probe_success", "{{instance}}", 0, 1, w=12, h=9, mappings=UPDOWN, thresholds=RED0,
         desc="Blackbox exporter probes every service endpoint like a client would"),
    stat("Scrape targets", "up", "{{job}} {{instance}}", 12, 1, w=12, h=9, mappings=UPDOWN, thresholds=RED0,
         desc="Prometheus 'up' metric: 1 if the last scrape succeeded"),
    stat("Live workers per model", "mri_workers_live", "{{model_id}}", 0, 10, w=8, h=5, thresholds=RED0,
         desc="Workers with a heartbeat in the last 30 s (from the job store)"),
    stat("API dependencies", "mri_dependency_up", "{{dependency}}", 8, 10, w=8, h=5, mappings=UPDOWN, thresholds=RED0),
    stat("Stale active jobs", "mri_stale_active_jobs", "stale", 16, 10, w=4, h=5,
         thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}]),
    stat("Firing alerts", 'count(ALERTS{alertstate="firing"}) or vector(0)', "alerts", 20, 10, w=4, h=5,
         thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}]),
    row("Jobs", 15),
    ts("Jobs by status", [('mri_jobs', "{{status}}")], 0, 16),
    ts("Job outcomes (per minute)", [('sum by (model_id, outcome) (rate(mri_worker_jobs_total[5m])) * 60',
                                      "{{model_id}} {{outcome}}")], 12, 16),
    row("Latency", 24),
    ts("Inference p50 / p95 by model", [
        ('histogram_quantile(0.5, sum by (le, model_id) (rate(mri_worker_stage_seconds_bucket{stage="inference"}[15m])))', "p50 {{model_id}}"),
        ('histogram_quantile(0.95, sum by (le, model_id) (rate(mri_worker_stage_seconds_bucket{stage="inference"}[15m])))', "p95 {{model_id}}")],
        0, 25, unit="s"),
    ts("Mean stage duration", [
        ('sum by (model_id, stage) (rate(mri_worker_stage_seconds_sum[15m])) / sum by (model_id, stage) (rate(mri_worker_stage_seconds_count[15m]))',
         "{{model_id}} {{stage}}")], 12, 25, unit="s"),
    row("GPU (DCGM)", 33),
    ts("GPU utilisation", [("DCGM_FI_DEV_GPU_UTIL", "GPU {{gpu}}")], 0, 34, w=8, unit="percent"),
    ts("GPU memory used", [("DCGM_FI_DEV_FB_USED", "GPU {{gpu}}")], 8, 34, w=8, unit="decmbytes"),
    ts("GPU temperature / power", [("DCGM_FI_DEV_GPU_TEMP", "temp GPU {{gpu}} (°C)"),
                                   ("DCGM_FI_DEV_POWER_USAGE", "power GPU {{gpu}} (W)")], 16, 34, w=8),
    row("API", 42),
    ts("API requests per second by status code", [
        ('sum by (code) (rate(mri_api_requests_total[5m]))', "{{code}}")], 0, 43, w=24, unit="reqps"),
]

dash = {"uid": "mri-platform", "title": "MRI Platform — Service Health & Performance", "tags": ["mri"],
        "timezone": "browser", "schemaVersion": 39, "version": 1, "refresh": "15s",
        "time": {"from": "now-1h", "to": "now"}, "panels": panels}
out = Path(__file__).resolve().parents[2] / "configs" / "grafana" / "dashboards" / "mri-platform.json"
out.write_text(json.dumps(dash, indent=2))
print("wrote", out, len(panels), "panels")
