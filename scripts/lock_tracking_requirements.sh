#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

UV_IMAGE="ghcr.io/astral-sh/uv:0.12.3-python3.12-trixie-slim"

docker run --rm \
  --volume "$PWD:/work" \
  --workdir /work \
  "$UV_IMAGE" \
  uv pip compile \
  --universal \
  --constraint requirements.lock.txt \
  --output-file mlops/tracking/requirements.lock.txt \
  mlops/tracking/requirements.in
