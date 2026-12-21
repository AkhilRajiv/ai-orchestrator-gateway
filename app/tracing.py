from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from opentelemetry import trace
from opentelemetry.propagate import extract, inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import Status, StatusCode

from app.config import settings

# Attribute names that must NEVER be written into OpenTelemetry spans
_SENSITIVE_ATTR_SUBSTRINGS = (
    "prompt",
    "response",
    "raw_text",
    "answer",
    "api_key",
    "authorization",
    "password",
    "secret",
    "token",
    "cookie",
    "email",
    "phone",
    "card",
    "ssn",
)

_STATE: Dict[str, Any] = {
    "initialized": False,
    "enabled": False,
    "exporter": "none",
    "status": "uninitialized",
    "detail": "",
}


def _sanitize_attributes(attributes: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not attributes:
        return {}
    clean: Dict[str, Any] = {}
    for key, value in attributes.items():
        lowered = key.lower()
        if any(bad in lowered for bad in _SENSITIVE_ATTR_SUBSTRINGS):
            continue
        if isinstance(value, (bool, int, float, str)):
            clean[key] = value
        elif isinstance(value, (list, tuple)):
            clean[key] = [str(v) for v in value[:20]]
        else:
            clean[key] = str(value)
    return clean


def configure_tracing(
    *,
    enabled: Optional[bool] = None,
    service_name: Optional[str] = None,
    exporter: Optional[str] = None,
    otlp_endpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Configures the OpenTelemetry SDK TracerProvider safely.
    - When exporter is 'none' (default), spans are still created with real trace/span IDs
      and W3C context propagation works, with zero network/console failures.
    - When exporter is 'console', exports spans via ConsoleSpanExporter.
    - When exporter is 'otlp', attempts to load opentelemetry-exporter-otlp-proto-http
      and degrades gracefully if that optional package or collector is unavailable.
    """
    is_enabled = settings.OTEL_ENABLED if enabled is None else enabled
    svc_name = settings.OTEL_SERVICE_NAME if service_name is None else service_name
    exp_mode = (settings.OTEL_EXPORTER if exporter is None else exporter).strip().lower()
    endpoint = settings.OTEL_EXPORTER_OTLP_ENDPOINT if otlp_endpoint is None else otlp_endpoint

    if _STATE["initialized"]:
        return get_tracing_status()

    if not is_enabled:
        _STATE.update({
            "initialized": True,
            "enabled": False,
            "exporter": "none",
            "status": "disabled",
            "detail": "OTEL_ENABLED is false.",
        })
        return get_tracing_status()

    resource = Resource.create({
        "service.name": svc_name,
        "service.version": settings.VERSION,
    })
    provider = TracerProvider(resource=resource)
    status = "local_sdk_no_exporter"
    detail = "SDK active; set OTEL_EXPORTER=console or otlp to export spans."

    if exp_mode == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        status = "console_exporter_active"
        detail = "Exporting spans to stdout via ConsoleSpanExporter."
    elif exp_mode == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            if not endpoint:
                status = "otlp_unconfigured"
                detail = "OTEL_EXPORTER=otlp requires OTEL_EXPORTER_OTLP_ENDPOINT."
            else:
                otlp_exporter = OTLPSpanExporter(endpoint=endpoint)
                provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
                status = "otlp_exporter_active"
                detail = f"Exporting spans via OTLP HTTP to {endpoint}."
        except ImportError:
            status = "otlp_exporter_missing"
            detail = (
                "Optional package opentelemetry-exporter-otlp-proto-http is not installed; "
                "running local SDK without remote export."
            )
        except Exception as exc:
            status = "otlp_exporter_error"
            detail = f"OTLP exporter initialization failed: {exc}"

    trace.set_tracer_provider(provider)
    _STATE.update({
        "initialized": True,
        "enabled": True,
        "exporter": exp_mode,
        "status": status,
        "detail": detail,
        "service_name": svc_name,
    })
    return get_tracing_status()


def get_tracer():
    return trace.get_tracer(settings.OTEL_SERVICE_NAME, settings.VERSION)


def get_tracing_status() -> Dict[str, Any]:
    return {
        "initialized": bool(_STATE["initialized"]),
        "enabled": bool(_STATE["enabled"]),
        "exporter": _STATE["exporter"],
        "status": _STATE["status"],
        "detail": _STATE["detail"],
    }


def get_current_trace_id_hex() -> Optional[str]:
    span = trace.get_current_span()
    if span is None:
        return None
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return None
    return format(ctx.trace_id, "032x")


def inject_trace_context() -> Dict[str, str]:
    """Serializes the active W3C trace context for propagation into Celery tasks."""
    carrier: Dict[str, str] = {}
    inject(carrier)
    return carrier


def extract_trace_context(carrier: Optional[Dict[str, str]]):
    """Restores W3C trace context from a Celery task payload."""
    if not carrier or not isinstance(carrier, dict):
        return None
    return extract(carrier)


@contextmanager
def start_span(
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
    context=None,
) -> Iterator[Any]:
    """
    Creates an OpenTelemetry span with sanitized attributes and safe error recording.
    Never throws due to tracing failures.
    """
    tracer = get_tracer()
    kwargs: Dict[str, Any] = {}
    if context is not None:
        kwargs["context"] = context

    with tracer.start_as_current_span(name, **kwargs) as span:
        safe_attrs = _sanitize_attributes(attributes)
        for k, v in safe_attrs.items():
            try:
                span.set_attribute(k, v)
            except Exception:
                pass
        try:
            yield span
        except Exception as exc:
            try:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
            except Exception:
                pass
            raise
