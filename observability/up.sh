#!/usr/bin/env bash
# Starts the trace backend(s) named in EVAL_OTEL_BACKENDS (default: phoenix),
# then prints the command to run the suite. Linux/Ubuntu; no Docker needed
# for phoenix/jaeger/mlflow, Docker only for tempo/signoz.
#
#   EVAL_OTEL_BACKENDS=phoenix,tempo observability/up.sh

set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKENDS="${EVAL_OTEL_BACKENDS:-phoenix}"

IFS=',' read -ra LIST <<< "$BACKENDS"
for raw in "${LIST[@]}"; do
    b="$(echo "$raw" | tr -d '[:space:]')"
    case "$b" in
        phoenix)
            if command -v phoenix >/dev/null; then
                (phoenix serve >"$DIR/.phoenix.log" 2>&1 &)
            elif command -v uvx >/dev/null; then
                (uvx arize-phoenix serve >"$DIR/.phoenix.log" 2>&1 &)
            else
                echo "phoenix: install first -- pip install arize-phoenix  (or use uv)"; continue
            fi
            echo "phoenix: http://localhost:6006  (log: observability/.phoenix.log)" ;;
        tempo)
            docker compose -f "$DIR/docker-compose.tempo.yml" up -d
            echo "grafana+tempo: http://localhost:3000  (OTLP on :4320)" ;;
        signoz)
            "$DIR/start-signoz.sh" ;;
        jaeger)
            if command -v jaeger >/dev/null; then
                (jaeger >"$DIR/.jaeger.log" 2>&1 &)
                echo "jaeger: http://localhost:16686"
            else
                echo "jaeger: download the all-in-one binary for your OS:"
                echo "  https://github.com/jaegertracing/jaeger/releases"; continue
            fi ;;
        mlflow)
            (mlflow server --host 127.0.0.1 --port 5000 >"$DIR/.mlflow.log" 2>&1 &)
            echo "mlflow: http://localhost:5000" ;;
        custom)
            echo "custom: exporting to \$OTEL_EXPORTER_OTLP_ENDPOINT" ;;
        *)
            echo "unknown backend: $b" ;;
    esac
done

cat <<EOF

Backends up. Run the suite with:

  EVAL_OTEL=1 EVAL_OTEL_BACKENDS=$BACKENDS deepeval test run test_agent.py
EOF
