# Observability: OTEL traces for the eval suite

With `EVAL_OTEL=1`, every `deepeval test run` is exported as an OpenTelemetry
trace tree to the backend(s) in `EVAL_OTEL_BACKENDS`, so anyone can come back
later and see how each eval ran and why it passed or failed:

```
eval.run                      one per `deepeval test run` (run_id, git sha, totals)
 └─ eval.case <test name>     one per test (layer, scenario, expected verdict, outcome)
     ├─ agent.answer          the agent's run for this case (backend, model, query)
     │   └─ react.step        one per ReAct step (thought, action)
     │       ├─ llm.call      the model call (api_style, message count)
     │       └─ tool.search_knowledge / tool.list_sections   (keywords, matches)
     └─ eval.metric (events)  each metric's name, score, threshold, verdict, reason
```

Failed cases render red (span status = ERROR). Metric results are span events,
visible in every backend's trace detail view.

## Choosing backends

`EVAL_OTEL_BACKENDS` is a comma list; any subset may run at once:

| backend   | runs on | UI | start it |
|-----------|---------|----|----------|
| `phoenix` (default) | any OS, no docker | `:6006` — LLM-aware trace tree | `pip install arize-phoenix && phoenix serve`, or `uvx arize-phoenix serve` |
| `jaeger`  | any OS, single binary | `:16686` — classic waterfall | `jaeger-<ver>-<os>-amd64` from jaeger releases, run it |
| `tempo`   | docker (or native binary + Grafana) | `:3000` Grafana → Explore → Tempo | `docker compose -f observability/docker-compose.tempo.yml up -d` |
| `signoz`  | docker only | `:3301` — dashboards + traces | `observability/start-signoz.sh` (Linux) |
| `mlflow`  | any OS, no docker | `:5000` — traces + run history | `pip install mlflow && mlflow server` |
| `custom`  | — | — | set `OTEL_EXPORTER_OTLP_ENDPOINT` |

Defaults: phoenix `:6006`, jaeger/signoz `:4318`, tempo `:4320`, mlflow `:5000`.
Override any with `EVAL_OTEL_<NAME>_ENDPOINT=http://host:port` (the
`/v1/traces` suffix is added automatically). If a backend is remote (e.g.
SigNoz on a Linux box), just point the endpoint variable at it — the
instrumentation doesn't care where it runs.

## Env vars

```shell
EVAL_OTEL=1                    # master switch (also implied by EVAL_OTEL_BACKENDS)
EVAL_OTEL_BACKENDS=phoenix     # comma list; more than one fans out
EVAL_OTEL_PHOENIX_ENDPOINT=... # per-backend endpoint overrides
EVAL_RUN_ID=my-run-42          # optional label grouping the run's traces
OTEL_SERVICE_NAME=jev-laya-eval
EVAL_OTEL_MLFLOW_EXPERIMENT_ID=0  # mlflow only: which experiment gets the traces
```

MLflow's `/v1/traces` endpoint rejects exports without an
`x-mlflow-experiment-id` header — the suite sends it automatically when the
`mlflow` backend is selected (default experiment `0`).

## Quickstart

Windows (no docker):

```powershell
pip install arize-phoenix
phoenix serve                                    # terminal 1
$env:EVAL_OTEL=1; deepeval test run test_agent.py  # terminal 2
# open http://localhost:6006 -> traces for the run
```

Linux/Ubuntu:

```bash
EVAL_OTEL_BACKENDS=phoenix,tempo observability/up.sh   # starts backends
EVAL_OTEL=1 EVAL_OTEL_BACKENDS=phoenix,tempo deepeval test run test_agent.py
```

## Files

- `otel_eval.py` — provider/exporter setup, span helpers, `observed_assert_test`
- `conftest.py` — `eval.run` + `eval.case` spans, outcomes, flush
- `agent.py` — `agent.answer` / `react.step` / `llm.call` / `tool.*` spans
- `tempo/tempo.yaml` — Tempo config (also works with the native binary)
- `grafana/provisioning/` — auto-wired Tempo datasource
- `docker-compose.tempo.yml` — Tempo + Grafana stack
- `start-signoz.sh` — shallow-clones SigNoz's pinned deploy bundle, `compose up`
- `up.sh` / `up.ps1` — start the backends named in `EVAL_OTEL_BACKENDS`
