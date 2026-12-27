"""Shared test setup.

DeepEval's end-of-run results table prints Unicode marks (⚠, ✓) which crash
with UnicodeEncodeError on a cp1252 Windows console. Reconfiguring stdout and
stderr for UTF-8 here -- at conftest import, long before the table prints --
removes the need for `PYTHONUTF8=1`. Streams that can't be reconfigured
(capture wrappers, pipes) are left alone.
"""

import os
import sys

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass

# --- Optional OTEL export of the eval run (see otel_eval.py) -----------------
#
# With EVAL_OTEL on, the session is one `eval.run` trace and every test gets an
# `eval.case` span nested under it, carrying the golden's scenario/layer and
# the test outcome. Everything below is a no-op when OTEL is disabled.

import subprocess

import pytest

import otel_eval

_run_span = None
_run_token = None
_case_span = None
_counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def pytest_sessionstart(session):
    global _run_span, _run_token
    tracer = otel_eval.tracer()
    if tracer is None:
        return
    from opentelemetry import context, trace

    _run_span = tracer.start_span(
        "eval.run",
        attributes=otel_eval._clean(
            {
                "eval.run_id": otel_eval.RUN_ID,
                "eval.command": " ".join(sys.argv),
                "eval.cwd": os.getcwd(),
                "eval.git_sha": _git_sha(),
                "eval.python": sys.version.split()[0],
            }
        ),
    )
    _run_token = context.attach(trace.set_span_in_context(_run_span))
    otel_eval.set_run_span(_run_span)


def _item_attrs(item) -> dict:
    """Attributes describing a test item, pulled from its parametrized golden."""
    attrs = {"eval.test_id": item.nodeid, "eval.run_id": otel_eval.RUN_ID}
    params = getattr(getattr(item, "callspec", None), "params", None) or {}
    for param in params.values():
        case = getattr(param, "golden", None) or param
        stage = getattr(param, "stage", None)
        metadata = getattr(case, "additional_metadata", None) or {}
        if stage is not None:
            attrs["eval.layer"] = getattr(stage, "name", "")
        if metadata:
            attrs["eval.scenario"] = metadata.get("scenario")
            attrs["eval.question_id"] = metadata.get("question_id")
            attrs["eval.expected_verdict"] = metadata.get("expected_verdict")
        if getattr(case, "input", None):
            attrs["eval.query"] = str(case.input)[:200]
    return attrs


@pytest.fixture(autouse=True)
def _otel_case_span(request):
    """Wrap each test's call phase in an `eval.case` span under the run span."""
    global _case_span
    tracer = otel_eval.tracer()
    if tracer is None:
        yield
        return
    with tracer.start_as_current_span(
        f"eval.case {request.node.name}", attributes=_item_attrs(request.node)
    ) as span:
        _case_span = span
        otel_eval.set_case_span(span)
        before = _test_cases_count()
        try:
            yield span
        finally:
            # deepeval has measured by now: attach this test's metric results.
            otel_eval.record_deepeval_results(before, span)
    _case_span = None
    otel_eval.set_case_span(None)


def _test_cases_count() -> int:
    try:
        from deepeval.test_run import global_test_run_manager

        test_run = global_test_run_manager.get_test_run()
        return len(test_run.test_cases or []) if test_run else 0
    except Exception:
        return 0


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "call" and _case_span is not None:
        _counts[report.outcome] = _counts.get(report.outcome, 0) + 1
        _case_span.set_attribute("eval.outcome", report.outcome)
        if report.failed:
            from opentelemetry.trace import Status, StatusCode

            summary = str(report.longrepr).splitlines()[-1][:500]
            _case_span.set_attribute("eval.error", summary)
            _case_span.set_status(Status(StatusCode.ERROR, summary))
    return report


def pytest_sessionfinish(session, exitstatus):
    global _run_span, _run_token
    if _run_span is not None:
        for key, count in _counts.items():
            _run_span.set_attribute(f"eval.tests_{key}", count)
        if exitstatus:
            from opentelemetry.trace import Status, StatusCode

            _run_span.set_status(Status(StatusCode.ERROR, f"pytest exit {exitstatus}"))
        _run_span.end()
        from opentelemetry import context

        context.detach(_run_token)
        _run_span = _run_token = None
    otel_eval.flush()
