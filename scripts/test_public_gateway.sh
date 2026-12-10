#!/usr/bin/env bash
set -euo pipefail

: "${PUBLIC_BASE_URL:?Set PUBLIC_BASE_URL to the public HTTPS origin}"
: "${PUBLIC_AUTH_USER:?Set PUBLIC_AUTH_USER}"
: "${PUBLIC_AUTH_PASSWORD:?Set PUBLIC_AUTH_PASSWORD}"

base="${PUBLIC_BASE_URL%/}"
tmp_headers="$(mktemp)"
trap 'rm -f "$tmp_headers"' EXIT

status="$(curl -sS -o /dev/null -w '%{http_code}' "$base/health")"
test "$status" = 401

status="$(curl -sS -o /dev/null -w '%{http_code}' \
  --user "$PUBLIC_AUTH_USER:not-the-password" "$base/health")"
test "$status" = 401

curl -fsS --user "$PUBLIC_AUTH_USER:$PUBLIC_AUTH_PASSWORD" \
  -D "$tmp_headers" "$base/health" | grep -q '"status":"ok"'

grep -qi '^strict-transport-security:.*max-age=' "$tmp_headers"
grep -qi '^x-content-type-options:.*nosniff' "$tmp_headers"
grep -qi '^x-frame-options:.*DENY' "$tmp_headers"
grep -qi '^content-security-policy:' "$tmp_headers"

status="$(curl -sS -o /dev/null -w '%{http_code}' \
  --user "$PUBLIC_AUTH_USER:$PUBLIC_AUTH_PASSWORD" "$base/openapi.json")"
test "$status" = 404

curl -fsS --user "$PUBLIC_AUTH_USER:$PUBLIC_AUTH_PASSWORD" \
  "$base/ready" | python3 -c 'import json,sys; assert json.load(sys.stdin)["ready"] is True'

printf 'PUBLIC GATEWAY ACCEPTANCE: PASSED (%s)\n' "$base"
