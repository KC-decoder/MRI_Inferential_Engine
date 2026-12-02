#!/usr/bin/env bash
# Create .env from .env.example with a random Orthanc password (idempotent).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then
  # add keys introduced after .env was created (never overwrite existing values)
  grep -q '^GRAFANA_PORT=' .env || echo "GRAFANA_PORT=3300" >> .env
  grep -q '^GRAFANA_ADMIN_PASSWORD=' .env || echo "GRAFANA_ADMIN_PASSWORD=$(openssl rand -hex 12)" >> .env
  echo ".env exists (missing keys added)"; exit 0
fi
cp .env.example .env
pw=$(openssl rand -hex 16)
user=$(grep '^ORTHANC_USER=' .env | cut -d= -f2)
b64=$(printf '%s:%s' "$user" "$pw" | base64 -w0)
sed -i "s|^ORTHANC_PASSWORD=.*|ORTHANC_PASSWORD=${pw}|" .env
sed -i "s|^ORTHANC_BASIC_AUTH=.*|ORTHANC_BASIC_AUTH=${b64}|" .env
sed -i "s|^GRAFANA_ADMIN_PASSWORD=.*|GRAFANA_ADMIN_PASSWORD=$(openssl rand -hex 12)|" .env
chmod 600 .env
echo ".env created"
