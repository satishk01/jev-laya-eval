"""Optional OpenTelemetry export of eval runs and agent internals.

Off by default; nothing is exported unless EVAL_OTEL=1 (or EVAL_OTEL_BACKENDS
is set). When on, each `deepeval test run` appears in the configured backend(s)
as a trace: an `eval.run` root span for the session, one `eval.case` span per
test, agent/tool/LLM spans from agent.py nested underneath, and each metric's
verdict as a span event -- so anyone can open the trace later and see how the
eval flowed and why each case passed or failed.

Backends are plain OTLP/HTTP endpoints, toggled with EVAL_OTEL_BACKENDS
(comma list, default "phoenix"):

    phoenix  http://localhost:6006/v1/traces   `phoenix serve` or `uvx arize-phoenix serve` (pip, no docker)
    jaeger   http://localhost:4318/v1/traces   jaeger all-in-one binary (no docker)
    tempo    http://localhost:4320/v1/traces   observability/docker-compose.tempo.yml
    signoz   http://localhost:4318/v1/traces   observability/start-signoz.sh (docker, linux)
    mlflow   http://localhost:5000/v1/traces   `mlflow server` (pip, no docker;
             its exporter also sends x-mlflow-experiment-id, default "0" --
             override with EVAL_OTEL_MLFLOW_EXPERIMENT_ID)
    custom   $OTEL_EXPORTER_OTLP_ENDPOINT

Any endpoint can be overridden with EVAL_OTEL_<NAME>_ENDPOINT (the URL needs no
"/v1/traces" suffix -- it is appended when missing). Several backends may be
listed at once to fan out, e.g. EVAL_OTEL_BACKENDS=phoenix,signoz. jaeger and
signoz share default port 4318, so running both at once needs one remapped via
its endpoint variable (or jaeger's own port flags).

No new dependencies: opentelemetry-sdk and the OTLP/HTTP exporter come in
with deepeval.
"""

import os
import sys
import uuid
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

ENABLED = os.environ.get("EVAL_OTEL", "").lower() in ("1", "true", "yes", "on") or bool(
    os.environ.get("EVAL_OTEL_BACKENDS")
)

# Identifies one `deepeval test run` invocation across all its case spans.
RUN_ID = os.environ.get("EVAL_RUN_ID") or uuid.uuid4().hex[:12]

BACKENDS = {
    "phoenix": "http://localhost:6006/v1/traces",
    "jaeger": "http://localhost:4318/v1/traces",
    "tempo": "http://localhost:4320/v1/traces",
    "signoz": "http://localhost:4318/v1/traces",
    "mlflow": "http://localhost:5000/v1/traces",
    "custom": None,  # resolved from OTEL_EXPORTER_OTLP_ENDPOINT
}

# Per-backend exporter headers. MLflow's OTLP endpoint refuses traces without
# the experiment they belong to: x-mlflow-experiment-id (default experiment 0).
def _backend_headers(name: str) -> dict | None:
    if name == "mlflow":
        return {
            "x-mlflow-experiment-id": os.environ.get(
                "EVAL_OTEL_MLFLOW_EXPERIMENT_ID", "0"
            )
        }
    return None

_tracer = None
_warned: set[str] = set()
# The currently open eval.run / eval.case spans. deepeval swaps in a
# NonRecordingSpan over the ambient context during tests, so helpers below
# address these explicitly instead of trusting get_current_span().
_run_span = None
_case_span = None
# Open spans created by otel_span, innermost last. deepeval's @observe spans
# sit between ours in the ambient context, so nesting falls back to this
# stack rather than the ambient span.
_stack: list = []


def set_run_span(span) -> None:
    global _run_span
    _run_span = span


def set_case_span(span) -> None:
    global _case_span
    _case_span = span


def _is_ours(span) -> bool:
    scope = getattr(span, "instrumentation_scope", None)
    return (
        span is not None
        and span.is_recording()
        and getattr(scope, "name", None) == "jev-laya-eval"
    )


def _target_span():
    """The ambient span when it is one of ours, else our open-case span."""
    span = trace.get_current_span()
    if _is_ours(span):
        return span
    return _stack[-1] if _stack else _case_span


def backend_endpoints() -> dict[str, str]:
    """{backend name: OTLP/HTTP traces endpoint} for everything enabled."""
    names = os.environ.get("EVAL_OTEL_BACKENDS", "phoenix")
    endpoints = {}
    for name in (n.strip().lower() for n in names.split(",") if n.strip()):
        if name == "custom":
            url = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        else:
            url = os.environ.get(f"EVAL_OTEL_{name.upper()}_ENDPOINT") or BACKENDS.get(name)
        if not url:
            _warn(f"EVAL_OTEL_BACKENDS includes unknown/unconfigured backend {name!r}; skipping")
            continue
        if not url.rstrip("/").endswith("/v1/traces"):
            url = url.rstrip("/") + "/v1/traces"
        endpoints[name] = url
    return endpoints


def _warn(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        print(f"[otel_eval] {message}", file=sys.stderr)


def tracer():
    """The eval tracer, or None when OTEL is off or the SDK is missing."""
    global _tracer, ENABLED
    if not ENABLED:
        return None
    if _tracer is None:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
        except ImportError as error:
            _warn(f"disabled: opentelemetry SDK not importable ({error})")
            ENABLED = False
            return None

        endpoints = backend_endpoints()
        if not endpoints:
            _warn("enabled but no backends resolved; nothing will be exported")
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": os.environ.get("OTEL_SERVICE_NAME", "jev-laya-eval"),
                    "service.version": "evals",
                }
            )
        )
        for name, url in endpoints.items():
            provider.add_span_processor(
                BatchSpanProcessor(
                    OTLPSpanExporter(endpoint=url, headers=_backend_headers(name))
                )
            )
            _warn(f"exporting traces to {name}: {url}")
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer("jev-laya-eval")
    return _tracer


def flush() -> None:
    """Push any buffered spans to the backends; call once at session end."""
    provider = trace.get_tracer_provider()
    if hasattr(provider, "force_flush"):
        try:
            provider.force_flush(timeout_millis=10_000)
        except Exception as error:  # never let export failure fail the suite
            _warn(f"flush failed: {error}")


def _clean(attributes: dict) -> dict:
    """OTEL attributes must be str/int/float/bool; stringify and trim the rest."""
    clean = {}
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value[:2000] if isinstance(value, str) else value
        elif isinstance(value, (list, tuple)):
            clean[key] = ", ".join(str(v) for v in value)[:2000]
        else:
            clean[key] = str(value)[:2000]
    return clean


@contextmanager
def otel_span(name: str, **attributes):
    """Current-span context manager; a no-op when OTEL is off.

    Usable as `with otel_span("react.step"):` or as a decorator
    `@otel_span("tool.search_knowledge")` with static attributes.
    """
    t = tracer()
    if t is None:
        yield None
        return
    # deepeval detaches the ambient context during tests, and its own
    # @observe spans (recording on confident-trace's provider, never exported)
    # would hijack ours as parents -- leaving dangling parent ids. Nest only
    # under spans from this module's own instrumentation scope; otherwise
    # attach to our open span stack, then the case (or run) span.
    context = None
    if not _is_ours(trace.get_current_span()):
        parent = (_stack[-1] if _stack else None) or _case_span or _run_span
        if parent is not None:
            context = trace.set_span_in_context(parent)
    with t.start_as_current_span(
        name, context=context, attributes=_clean(attributes)
    ) as span:
        _stack.append(span)
        try:
            yield span
        finally:
            _stack.pop()


def set_attrs(**attributes) -> None:
    """Set attributes on whatever span is current (the case span during tests)."""
    span = _target_span()
    if span is not None and span.is_recording():
        span.set_attributes(_clean(attributes))


def mark_error(exc: BaseException) -> None:
    span = trace.get_current_span()
    if span is not None and span.is_recording():
        span.record_exception(exc)
        span.set_status(Status(StatusCode.ERROR, str(exc)))


def record_metrics(metrics) -> None:
    """Attach each measured metric's verdict to the current span as an event.

    Every metric in the suite reports .name/.score/.threshold/.success/.reason,
    so this works for all of them (ToolCallValidationMetric, FuzzyMatchMetric,
    JevQuestionMetric, ExpectedVerdictMetric, ...). Events render as span logs
    in Jaeger/Tempo and as events in Phoenix/SigNoz.
    """
    # Metrics belong to the case being asserted: write them on that span
    # directly -- the ambient span may be deepeval's own (dropped) span.
    span = _case_span
    if span is None or not span.is_recording():
        return
    if metrics is not None and not isinstance(metrics, (list, tuple)):
        metrics = [metrics]
    results = []
    for metric in metrics or []:
        # deepeval measures copies, not our objects: skip metrics that were
        # never measured here (their results land via record_deepeval_results).
        if (
            getattr(metric, "score", None) is None
            and getattr(metric, "success", None) is None
            and getattr(metric, "reason", None) is None
        ):
            continue
        name = getattr(metric, "name", None) or getattr(metric, "__name__", "?")
        success = getattr(metric, "success", None)
        score = getattr(metric, "score", None)
        span.add_event(
            "eval.metric",
            attributes=_clean(
                {
                    "metric.name": name,
                    "metric.score": "" if score is None else round(float(score), 4),
                    "metric.threshold": getattr(metric, "threshold", ""),
                    "metric.success": "" if success is None else bool(success),
                    "metric.error": getattr(metric, "error", None),
                    "metric.reason": getattr(metric, "reason", None),
                }
            ),
        )
        results.append(success)
    if results:
        span.set_attribute("eval.metrics_total", len(results))
        span.set_attribute(
            "eval.metrics_failed", sum(1 for s in results if s is False)
        )


def record_deepeval_results(start_index: int, span) -> None:
    """Attach this test's measured deepeval results to its case span.

    deepeval measures copies of the metrics we pass in, so the results are
    read back from the test run's api test cases appended since
    ``start_index`` -- this covers assert_test metrics, span-attached
    (structured-layer) metrics, and tests with several asserts.
    """
    if span is None or not span.is_recording():
        return
    try:
        from deepeval.test_run import global_test_run_manager

        test_run = global_test_run_manager.get_test_run()
        cases = (test_run.test_cases or []) if test_run else []
    except Exception:
        return
    for case in cases[start_index:]:
        span.set_attributes(
            _clean(
                {
                    "eval.input": getattr(case, "input", None),
                    "eval.actual_output": getattr(case, "actual_output", None),
                    "eval.success": getattr(case, "success", None),
                }
            )
        )
        for metric_data in case.metrics_data or []:
            span.add_event(
                "eval.metric",
                attributes=_clean(
                    {
                        "metric.name": getattr(metric_data, "name", None),
                        "metric.score": getattr(metric_data, "score", None),
                        "metric.threshold": getattr(metric_data, "threshold", None),
                        "metric.success": getattr(metric_data, "success", None),
                        "metric.error": getattr(metric_data, "error", None),
                        "metric.reason": getattr(metric_data, "reason", None),
                        "metric.model": getattr(metric_data, "evaluation_model", None),
                    }
                ),
            )


def observed_assert_test(*args, **kwargs):
    """deepeval.assert_test plus OTEL recording of the metrics it ran.

    Drop-in wrapper: same signature, records each metric's score/verdict on the
    current case span even when the assert fails.
    """
    from deepeval import assert_test

    metrics = kwargs.get("metrics")
    if metrics is None and len(args) > 1:
        metrics = args[1]
    try:
        return assert_test(*args, **kwargs)
    finally:
        record_metrics(metrics)
