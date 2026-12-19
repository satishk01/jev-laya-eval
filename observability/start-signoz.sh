#!/usr/bin/env bash
# Brings up a self-hosted SigNoz stack. Requires Docker + docker compose
# (Linux/Ubuntu; on Windows use WSL2 or run SigNoz on another host and point
# EVAL_OTEL_SIGNOZ_ENDPOINT at it).
#
#   observability/start-signoz.sh          # clone deploy bundle + compose up
#   observability/start-signoz.sh down     # tear it down
#
# Pin a release with SIGNOZ_TAG=vX.Y.Z; defaults to the newest tagged release.

set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="$DIR/.signoz"

if [ ! -d "$TARGET/deploy/docker" ]; then
    TAG="${SIGNOZ_TAG:-}"
    if [ -z "$TAG" ]; then
        TAG="$(git ls-remote --tags https://github.com/SigNoz/signoz.git \
            | awk '{print $2}' | sed 's|refs/tags/||' | grep -E '^v[0-9.]+$' \
            | sort -V | tail -1)"
        echo "latest SigNoz tag: $TAG (override with SIGNOZ_TAG=...)"
    fi
    rm -rf "$TARGET"
    git clone --depth 1 --branch "$TAG" https://github.com/SigNoz/signoz.git "$TARGET"
fi

if [ "${1:-up}" = "down" ]; then
    docker compose -f "$TARGET/deploy/docker/docker-compose.yaml" down
    exit 0
fi

docker compose -f "$TARGET/deploy/docker/docker-compose.yaml" up -d
cat <<'EOF'

SigNoz is starting (first pull takes a few minutes).
  UI          -> http://localhost:3301
  OTLP/HTTP   -> http://localhost:4318/v1/traces
  OTLP/gRPC   -> localhost:4317

Run the suite with:  EVAL_OTEL_BACKENDS=signoz   (or phoenix,signoz to fan out)
EOF
