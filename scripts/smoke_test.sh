#!/usr/bin/env bash
# Minimal end-to-end check against the running stack: health, upload DICOM, run TotalSegmentator,
# verify SEG reached Orthanc, then restart the API and verify the job is still there (persistence).
set -euo pipefail
cd "$(dirname "$0")/.."
API=${API_URL:-http://localhost:8100}
OHIF=${OHIF_URL:-http://localhost:3030}
PY=${PY:-.venv/bin/python}
echo "health: $(curl -fsS $API/health)"
curl -fsS $API/ready | $PY -c "import json,sys; d=json.load(sys.stdin); print('ready:', d); assert d['ready']"
zipf=$(mktemp --suffix=.zip)
$PY - "$zipf" <<'EOF'
import glob, sys, zipfile
with zipfile.ZipFile(sys.argv[1], "w") as z:
    for f in sorted(glob.glob("data/samples/idc_dicom/**/*.dcm", recursive=True)):
        z.write(f, f.split("/")[-1])
EOF
sid=$(curl -fsS -F "files=@${zipf};type=application/zip" $API/studies/upload | $PY -c "import json,sys;print(json.load(sys.stdin)['study_id'])")
echo "study: $sid"
jid=$(curl -fsS -H 'content-type: application/json' -d "{\"study_id\":\"$sid\",\"model_id\":\"totalsegmentator_mri\"}" \
      $API/inference/jobs | $PY -c "import json,sys;d=json.load(sys.stdin);print(d['job_id'])")
echo "job: $jid"
for i in $(seq 1 300); do
  st=$(curl -fsS $API/inference/jobs/$jid | $PY -c "import json,sys;print(json.load(sys.stdin)['status'])")
  [[ $st == REVIEW_REQUIRED || $st == COMPLETED || $st == FAILED ]] && break; sleep 2
done
echo "status: $st"; [[ $st != FAILED ]]
curl -fsS $API/inference/jobs/$jid/measurements | $PY -c "
import json,sys; m=json.load(sys.stdin)['model_output']; print(len(m),'structures;', [(r['structure'], round(r['volume_ml'],1)) for r in m if r['structure'] in ('liver','spleen')])"
uid=$(curl -fsS $API/studies/$sid | $PY -c "import json,sys;print(json.load(sys.stdin)['study_uid'])")
curl -fsS "$OHIF/dicom-web/studies/$uid/series" | $PY -c "
import json,sys; mods=sorted({s['00080060']['Value'][0] for s in json.load(sys.stdin)}); print('DICOMweb series modalities:', mods); assert 'SEG' in mods"
bash scripts/compose.sh restart api >/dev/null
for i in $(seq 1 30); do curl -fsS $API/health >/dev/null 2>&1 && break; sleep 1; done
curl -fsS $API/inference/jobs/$jid | $PY -c "import json,sys;d=json.load(sys.stdin);print('after API restart:', d['job_id'], d['status'])"
echo "OHIF viewer: $OHIF/viewer?StudyInstanceUIDs=$uid"
echo SMOKE OK
