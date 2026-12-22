#!/usr/bin/env bash
# Run verification only, in the existing MRI image. No service is restarted.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
platform_root="${MRI_PLATFORM_ROOT:-$(dirname "$repo_root")/mri-inference-platform}"
bundle_root="${BRATS_BUNDLE_ROOT:-$platform_root/data/weights/monai/brats_mri_segmentation}"
image="${MRI_VERIFICATION_IMAGE:-mri-platform:8d6c230cc6e6}"
gpu="${MRI_VERIFICATION_GPU:-0}"
output_root="${MRI_VERIFICATION_OUTPUT_DIR:-$repo_root/artifacts/pretrained-initialization}"

platform_root="$(cd -- "$platform_root" && pwd)"
bundle_root="$(cd -- "$bundle_root" && pwd)"
test -f "$bundle_root/models/model.pt"
image_id="$(docker image inspect "$image" --format '{{.Id}}')"
mkdir -p -- "$output_root"
output_root="$(cd -- "$output_root" && pwd)"

source_identity="$(python3 - "$repo_root" "$platform_root" <<'PYCODE'
import json
import subprocess
import sys
result = {}
for label, root in zip(("federated", "inference"), sys.argv[1:]):
    head = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", root, "status", "--porcelain"], text=True)
    result[label] = {"head": head, "dirty": bool(status), "status": status.splitlines()}
print(json.dumps(result))
PYCODE
)"

docker run --rm --network none --read-only --tmpfs /tmp:rw,size=256m \
  --runtime nvidia \
  -e NVIDIA_VISIBLE_DEVICES="$gpu" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/matplotlib \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -e VERIFICATION_CONTAINER_IMAGE="$image_id" \
  -e VERIFICATION_SOURCE_IDENTITY="$source_identity" \
  -v "$repo_root:/review:ro" \
  -v "$platform_root:/platform:ro" \
  -v "$bundle_root:/bundle:ro" \
  -v "$output_root:/evidence:rw" \
  -w /review --entrypoint python "$image_id" \
  scripts/verify_pretrained_initialization.py \
  --platform-root /platform --bundle-root /bundle --data-root /review \
  --device cuda:0 --output /evidence/verification.json "$@"
