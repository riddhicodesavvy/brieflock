from __future__ import annotations

import time
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.logging_config import logger
from app.services.prompt_builder import OPTIMIZED_RULES_PROMPT


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str = "MODEL_UNAVAILABLE",
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail


@dataclass
class AdaptionRawResponse:
    raw_text: str
    response_id: str | None
    resolved_model: str
    latency_ms: int
    cost_usd: float | None
    usage_json: dict


ADAPTIVE_SYSTEM_INSTRUCTIONS = (
    f"{OPTIMIZED_RULES_PROMPT}\n\n"
    "You are BriefLock Adaptive, an architectural requirement auditor. "
    "Return ONLY valid JSON matching the schema. Do not call web search or code execution. "
    "When conditional client approval appears in Dated Meeting Notes, mark CHANGED_WITH_PERMISSION "
    "only if every stated condition is explicitly confirmed as met in the notes or latest schedule; "
    "otherwise mark BROKEN_PROMISE (if contradicted) or NOT_ENOUGH_INFO (if condition fulfillment is unconfirmed)."
)


def _classify_adaption_exception(exc: Exception) -> ProviderError:
    status_code = getattr(exc, "status_code", None)
    err_text = str(exc).strip()
    lower = err_text.casefold()

    # Never leak API key in logs or user messages
    if "pt_live_" in err_text:
        err_text = "[REDACTED_CREDENTIAL_ERROR]"

    if status_code == 402 or any(
        kw in lower for kw in ("credit", "insufficient balance", "quota exceeded", "billing", "payment required")
    ):
        return ProviderError(
            "Adaption account credits are exhausted or billing limit reached.",
            code="ADAPTION_CREDITS_EXHAUSTED",
            detail=err_text[:400],
        )
    if status_code == 429 or "rate limit" in lower or "too many requests" in lower:
        return ProviderError(
            "Adaption API rate limit reached. Please retry shortly.",
            code="ADAPTION_RATE_LIMIT",
            detail=err_text[:400],
        )
    if status_code in (401, 403):
        return ProviderError(
            "Adaption API authentication or stack authorization failed.",
            code="ADAPTION_AUTH_ERROR",
            detail="Verify ADAPTION_API_KEY and permissions for ADAPTION_MODEL_ID on the server.",
        )
    if status_code == 404:
        return ProviderError(
            "Configured Adaption inference stack was not found or is inactive.",
            code="ADAPTION_MODEL_NOT_FOUND",
            detail=err_text[:400],
        )
    if "timeout" in lower or "timed out" in lower:
        return ProviderError(
            "Adaption inference request timed out.",
            code="ADAPTION_TIMEOUT",
            detail=err_text[:400],
        )
    return ProviderError(
        "BriefLock Adaptive (Adaption) service is temporarily unavailable.",
        code="MODEL_UNAVAILABLE",
        detail=err_text[:400],
    )


def call_adaption_responses_api(
    *,
    prompt_input: str,
    allow_external_learning: bool,
    settings: Settings | None = None,
) -> AdaptionRawResponse:
    """
    Calls the configured Adaption Inference Stack via the official `adaption` Responses API.
    - Passes full BriefLock audit instructions with every request.
    - Disables web_search and code_execution tools cleanly.
    - Enables self_improvement/agentic_memory/store ONLY when explicit consent is granted.
    """
    cfg = settings or get_settings()
    api_key = (cfg.adaption_api_key or "").strip()
    model_id = (cfg.adaption_model_id or "").strip()

    if not api_key or not model_id:
        raise ProviderError(
            "BriefLock Adaptive is not configured on this server.",
            code="MODEL_UNAVAILABLE",
            detail="Set server-side ADAPTION_API_KEY and ADAPTION_MODEL_ID.",
        )

    from adaption import Adaption, AdaptionError

    started = time.perf_counter()
    tools_payload = [{"type": "file_search"}] if cfg.adaption_enable_file_search else []
    tool_choice = "auto" if cfg.adaption_enable_file_search else "none"

    try:
        client = Adaption(
            api_key=api_key,
            timeout=cfg.adaption_request_timeout_seconds,
            max_retries=1,
        )
        response = client.responses.create(
            model=model_id,
            instructions=ADAPTIVE_SYSTEM_INSTRUCTIONS,
            input=prompt_input,
            max_output_tokens=cfg.adaption_max_output_tokens,
            temperature=0.0,
            tools=tools_payload,  # type: ignore[arg-type]
            tool_choice=tool_choice,  # type: ignore[arg-type]
            self_improvement=allow_external_learning,
            agentic_memory=allow_external_learning,
            store=allow_external_learning,
        )
    except AdaptionError as exc:
        logger.warning(
            "Adaption inference error",
            extra={
                "extra_fields": {
                    "model_id": model_id,
                    "status_code": getattr(exc, "status_code", None),
                }
            },
        )
        raise _classify_adaption_exception(exc) from exc
    except Exception as exc:
        logger.warning(
            "Unexpected Adaption provider exception",
            extra={"extra_fields": {"model_id": model_id, "error_type": type(exc).__name__}},
        )
        raise _classify_adaption_exception(exc) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)

    if getattr(response, "status", None) == "failed" or getattr(response, "error", None):
        err_obj = getattr(response, "error", None)
        raise ProviderError(
            "Adaption model response returned a failed status.",
            code="MODEL_UNAVAILABLE",
            detail=str(err_obj)[:400] if err_obj else "Response status was failed.",
        )

    raw_text = (getattr(response, "output_text", None) or "").strip()
    usage_obj = getattr(response, "usage", None)
    cost_usd: float | None = None
    usage_json: dict = {}
    if usage_obj is not None:
        raw_cost = getattr(usage_obj, "cost", None)
        if raw_cost is not None:
            try:
                cost_usd = float(raw_cost)
            except (TypeError, ValueError):
                cost_usd = None
        usage_json = {
            "input_tokens": getattr(usage_obj, "input_tokens", None),
            "output_tokens": getattr(usage_obj, "output_tokens", None),
            "total_tokens": getattr(usage_obj, "total_tokens", None),
            "cost_usd": cost_usd,
        }

    resolved_model = getattr(response, "model", None) or model_id
    return AdaptionRawResponse(
        raw_text=raw_text,
        response_id=getattr(response, "id", None),
        resolved_model=f"{model_id} ({resolved_model})",
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        usage_json=usage_json,
    )


def check_adaption_availability(settings: Settings | None = None) -> dict:
    """Reports honest configuration and stack availability without leaking credentials."""
    cfg = settings or get_settings()
    api_key = (cfg.adaption_api_key or "").strip()
    model_id = (cfg.adaption_model_id or "").strip()
    if not api_key or not model_id:
        return {
            "available": False,
            "configured": False,
            "modelId": model_id or None,
            "detail": "ADAPTION_API_KEY or ADAPTION_MODEL_ID is not configured.",
            "directFeedbackApiSupported": False,
            "externalLearningDefaultEnabled": cfg.adaption_allow_external_learning,
        }

    # Verify configured stack exists and is active via lightweight read-only stacks.list()
    try:
        from adaption import Adaption, AdaptionError

        client = Adaption(api_key=api_key, timeout=8.0, max_retries=0)
        stacks = client.stacks.list()
        matched = next(
            (
                s
                for s in getattr(stacks, "data", [])
                if getattr(s, "api_model_id", None) == model_id
                or getattr(s, "model_id", None) == model_id
                or getattr(s, "id", None) == model_id
            ),
            None,
        )
        if matched is None:
            return {
                "available": False,
                "configured": True,
                "modelId": model_id,
                "detail": f"Stack '{model_id}' not found in Adaption account.",
                "directFeedbackApiSupported": False,
                "externalLearningDefaultEnabled": cfg.adaption_allow_external_learning,
            }
        is_active = getattr(matched, "status", None) == "active"
        return {
            "available": is_active,
            "configured": True,
            "modelId": model_id,
            "resolvedModel": getattr(matched, "model", None),
            "detail": (
                f"Active stack ({getattr(matched, 'model', 'adaption')})"
                if is_active
                else f"Stack status: {getattr(matched, 'status', 'unknown')}"
            ),
            "directFeedbackApiSupported": False,
            "externalLearningDefaultEnabled": cfg.adaption_allow_external_learning,
        }
    except Exception as exc:
        return {
            "available": False,
            "configured": True,
            "modelId": model_id,
            "detail": _classify_adaption_exception(exc).message,
            "directFeedbackApiSupported": False,
            "externalLearningDefaultEnabled": cfg.adaption_allow_external_learning,
        }
