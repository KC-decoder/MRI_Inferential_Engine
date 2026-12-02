#!/usr/bin/env bash
# docker compose wrapper that loads .env and the built image id (for provenance).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a
source .env
[[ -f .image.env ]] && source .image.env
set +a
exec docker compose "$@"
