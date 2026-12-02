#!/usr/bin/env bash
# Build the platform image and record its identity (.image.env) for provenance.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=$(git rev-parse --verify -q HEAD 2>/dev/null || echo "src-sha256:$(find models services configs -type f \( -name "*.py" -o -name "*.yaml" -o -name "*.json" -o -name "*.js" \) | sort | xargs sha256sum | sha256sum | cut -c1-16)")
# uncommitted changes are flagged so provenance never claims a clean commit for modified code
if git rev-parse --verify -q HEAD >/dev/null 2>&1 && ! git diff --quiet HEAD -- . 2>/dev/null; then commit="${commit}-dirty"; fi
# write the commit first: compose.sh sources .image.env, so a stale value would override the build arg
printf 'PLATFORM_GIT_COMMIT=%s\nPLATFORM_IMAGE_ID=\n' "$commit" > .image.env
bash scripts/compose.sh build api
printf 'PLATFORM_GIT_COMMIT=%s\nPLATFORM_IMAGE_ID=%s\n' "$commit" "$(docker image inspect mri-platform:dev --format '{{.Id}}')" > .image.env
cat .image.env
