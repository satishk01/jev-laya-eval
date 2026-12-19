# Starts local trace backends on Windows without Docker.
#   powershell -File observability\up.ps1                 # uses EVAL_OTEL_BACKENDS or 'phoenix'
#   powershell -File observability\up.ps1 -Backends phoenix,jaeger
#
# tempo/signoz need Docker; on this machine use phoenix, jaeger or mlflow,
# or run the compose stacks on a Linux host and point EVAL_OTEL_*_ENDPOINT at it.

param([string]$Backends = $(if ($env:EVAL_OTEL_BACKENDS) { $env:EVAL_OTEL_BACKENDS } else { "phoenix" }))

$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path

foreach ($raw in $Backends.Split(',')) {
    switch ($raw.Trim()) {
        "phoenix" {
            if (Get-Command phoenix -ErrorAction SilentlyContinue) {
                Start-Process phoenix -ArgumentList "serve"
                Write-Host "phoenix: http://localhost:6006"
            } elseif (Get-Command uvx -ErrorAction SilentlyContinue) {
                Start-Process uvx -ArgumentList "arize-phoenix", "serve"
                Write-Host "phoenix: http://localhost:6006 (via uvx)"
            } else {
                Write-Host "phoenix: install first -- pip install arize-phoenix  (or: uvx arize-phoenix serve)"
            }
        }
        "jaeger" {
            if (Get-Command jaeger -ErrorAction SilentlyContinue) {
                Start-Process jaeger
                Write-Host "jaeger: http://localhost:16686"
            } else {
                Write-Host "jaeger: download jaeger-*-windows-amd64.zip, unzip, put jaeger.exe on PATH:"
                Write-Host "  https://github.com/jaegertracing/jaeger/releases"
            }
        }
        "mlflow" {
            Start-Process mlflow -ArgumentList "server", "--host", "127.0.0.1", "--port", "5000"
            Write-Host "mlflow: http://localhost:5000"
        }
        "tempo" {
            Write-Host "tempo needs its companion Grafana UI. Natively on Windows:"
            Write-Host "  1. tempo_3.1.2_windows_amd64.tar.gz -> tempo.exe"
            Write-Host "  2. tempo.exe -config.file observability\tempo\tempo.yaml"
            Write-Host "  3. Grafana Windows installer; add a Tempo datasource at http://localhost:3200"
            Write-Host "  On Linux: docker compose -f observability/docker-compose.tempo.yml up -d"
        }
        "signoz" {
            Write-Host "signoz needs Docker (ClickHouse). Run it on a Linux host, then set"
            Write-Host "  EVAL_OTEL_SIGNOZ_ENDPOINT=http://<host>:4318"
        }
        default { Write-Host "unknown backend: $raw" }
    }
}

Write-Host ""
Write-Host "Run the suite with:"
Write-Host "  `$env:EVAL_OTEL=1; `$env:EVAL_OTEL_BACKENDS='$Backends'; deepeval test run test_agent.py"
