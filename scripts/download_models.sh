#!/usr/bin/env bash
# Download pretrained weights into data/weights (persistent cache, outside Git) and verify checksums.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export TOTALSEG_HOME_DIR=$PWD/data/weights/totalsegmentator
mkdir -p data/weights/monai
$PY - <<'EOF'
from totalsegmentator.config import setup_totalseg, set_config_key
from totalsegmentator.libs import download_pretrained_weights
setup_totalseg()
set_config_key("send_usage_stats", False)   # upstream default is True
for t in [850, 851, 852, 853]:              # total_mr: default (850+851), fast (852), fastest (853)
    download_pretrained_weights(t)
from huggingface_hub import snapshot_download
snapshot_download("MONAI/brats_mri_segmentation", revision="370f7f9d062745fbac445e7fe6d6616d35df04ec",
                  local_dir="data/weights/monai/brats_mri_segmentation")
EOF
echo "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae  data/weights/monai/brats_mri_segmentation/models/model.pt" | sha256sum -c -
find data/weights/totalsegmentator -name checkpoint_final.pth -print0 | xargs -0 sha256sum | sed "s|$PWD/||" | tee data/weights/totalsegmentator.sha256
