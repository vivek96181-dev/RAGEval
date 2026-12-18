from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic, sleep

import httpx

from app.core.settings import Settings

OLLAMA_MODELS: tuple[str, ...] = ("qwen2.5:3b", "qwen3:4b", "qwen2.5:1.5b")
GROQ_MODELS: tuple[str, ...] = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")

_inference_lock = Lock()
active_model: str | None = None
last_cold_model: bool = False

_status_cache_lock = Lock()
_groq_models_cache: tuple[float, list[str], str | None] = (0.0, [], None)


class LLMError(ValueError):
    """Structured error raised for provider configuration, consent, timeout, or quota failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "unavailable",
        provider: str = "ollama",
        retry_after: float | None = None,
        quota_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.provider = provider
        self.retry_after = retry_after
        self.quota_exhausted = quota_exhausted


@dataclass
class UsageTracker:
    """Tracks per-run request counts, token usage, retries, and provider rate limits."""

    provider: str = "ollama"
    model: str = "qwen2.5:3b"
    max_requests: int | None = None
    max_tokens: int | None = None
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retries: int = 0
    cache_hits: int = 0
    rate_limit: dict = field(default_factory=dict)

    def check_budget(self) -> None:
        if self.max_requests is not None and self.requests >= self.max_requests:
            raise LLMError(
                f"Request budget reached ({self.requests}/{self.max_requests}) for {self.provider}. Switch to Local Ollama or adjust budget.",
                code="budget_exceeded",
                provider=self.provider,
                quota_exhausted=True,
            )
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            raise LLMError(
                f"Token budget reached ({self.total_tokens}/{self.max_tokens}) for {self.provider}. Switch to Local Ollama or adjust budget.",
                code="budget_exceeded",
                provider=self.provider,
                quota_exhausted=True,
            )

    def record(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        rate_limit: dict | None = None,
    ) -> None:
        self.requests += 1
        self.prompt_tokens += max(0, int(prompt_tokens or 0))
        self.completion_tokens += max(0, int(completion_tokens or 0))
        computed = total_tokens or (prompt_tokens + completion_tokens)
        self.total_tokens += max(0, int(computed or 0))
        if rate_limit:
            self.rate_limit = rate_limit

    def summary(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "retries": self.retries,
            "cache_hits": self.cache_hits,
            "budget_requests": self.max_requests,
            "budget_tokens": self.max_tokens,
            "rate_limit": self.rate_limit,
        }


@dataclass(frozen=True)
class ProviderContext:
    provider: str
    cloud_consent: bool = False
    model: str | None = None
    tracker: UsageTracker | None = None


_active_ctx: ContextVar[ProviderContext | None] = ContextVar(
    "rageval_llm_ctx", default=None
)


def infer_provider(model: str | None = None, explicit_provider: str | None = None) -> str:
    """Resolve provider strictly without silently mixing local and cloud engines."""
    if explicit_provider in ("ollama", "groq"):
        return explicit_provider
    if model in GROQ_MODELS:
        return "groq"
    if model in OLLAMA_MODELS:
        return "ollama"
    return Settings().llm_provider


def resolve_model(provider: str, model: str | None = None) -> str:
    """Return a compatible model identifier for the chosen provider."""
    settings = Settings()
    cleaned = (model or "").strip()
    if provider == "groq":
        if cleaned in GROQ_MODELS or ("/" in cleaned and cleaned not in OLLAMA_MODELS):
            return cleaned
        return settings.groq_model
    if cleaned and cleaned != "none" and cleaned not in GROQ_MODELS:
        return cleaned
    return settings.ollama_model


def current_context() -> ProviderContext:
    ctx = _active_ctx.get()
    if ctx is not None:
        return ctx
    settings = Settings()
    return ProviderContext(
        provider=settings.llm_provider,
        cloud_consent=False,
        model=resolve_model(settings.llm_provider),
        tracker=None,
    )


def new_tracker(provider: str, model: str) -> UsageTracker:
    settings = Settings()
    is_groq = provider == "groq"
    return UsageTracker(
        provider=provider,
        model=model,
        max_requests=settings.groq_max_requests_per_run if is_groq else None,
        max_tokens=settings.groq_max_tokens_per_run if is_groq else None,
    )


@contextmanager
def provider_context(
    provider: str | None = None,
    *,
    cloud_consent: bool = False,
    model: str | None = None,
    tracker: UsageTracker | None = None,
):
    resolved_provider = infer_provider(model=model, explicit_provider=provider)
    resolved_model = resolve_model(resolved_provider, model)
    parent = _active_ctx.get()
    reuse_parent = (
        parent is not None
        and parent.tracker is not None
        and parent.provider == resolved_provider
    )
    active_tracker = tracker or (
        parent.tracker
        if reuse_parent
        else new_tracker(resolved_provider, resolved_model)
    )
    token = _active_ctx.set(
        ProviderContext(
            provider=resolved_provider,
            cloud_consent=cloud_consent,
            model=resolved_model,
            tracker=active_tracker,
        )
    )
    try:
        yield active_tracker
    finally:
        _active_ctx.reset(token)


def context_byte_budget(
    provider: str | None = None, model: str | None = None, route: str = "factual"
) -> int:
    """Return model-aware UTF-8 byte budget for assembled evidence context."""
    ctx = current_context()
    prov = provider or ctx.provider
    if prov == "groq":
        return 5200 if route == "factual" else 7600
    return 2400 if route == "factual" else 3600


def _extract_json_dict(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty JSON response")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model did not return a JSON object")


def _parse_rate_headers(headers: httpx.Headers) -> dict:
    info = {}
    for header, key in (
        ("retry-after", "retry_after_s"),
        ("x-ratelimit-remaining-requests", "remaining_requests"),
        ("x-ratelimit-remaining-tokens", "remaining_tokens"),
        ("x-ratelimit-reset-requests", "reset_requests"),
        ("x-ratelimit-reset-tokens", "reset_tokens"),
    ):
        val = headers.get(header)
        if val is not None:
            info[key] = val
    return info


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw.strip().rstrip("s")))
    except ValueError:
        return None


def _ollama_chat(
    model: str,
    system: str,
    payload: dict,
    num_predict: int,
    settings: Settings,
    tracker: UsageTracker | None,
) -> dict:
    global active_model, last_cold_model
    ollama_url = settings.ollama_url.rstrip("/")
    timeout = max(45.0, float(settings.llm_request_timeout))
    max_attempts = 1 + settings.llm_max_retries
    last_exc: Exception | None = None

    with _inference_lock:
        for attempt in range(max_attempts):
            try:
                cold = active_model != model
                if active_model and active_model != model:
                    httpx.post(
                        f"{ollama_url}/api/generate",
                        json={"model": active_model, "keep_alive": 0},
                        timeout=10,
                        trust_env=False,
                    ).raise_for_status()
                    active_model = None
                response = httpx.post(
                    f"{ollama_url}/api/chat",
                    timeout=timeout,
                    trust_env=False,
                    json={
                        "model": model,
                        "stream": False,
                        "format": "json",
                        "think": False,
                        "keep_alive": 120,
                        "options": {
                            "num_ctx": 4096,
                            "num_predict": num_predict,
                            "temperature": 0,
                            "seed": 42,
                        },
                        "messages": [
                            {"role": "system", "content": system},
                            {
                                "role": "user",
                                "content": json.dumps(payload, ensure_ascii=False),
                            },
                        ],
                    },
                )
                response.raise_for_status()
                body = response.json()
                active_model = model
                last_cold_model = cold
                result = _extract_json_dict(body["message"]["content"])
                if tracker is not None:
                    tracker.record(
                        prompt_tokens=body.get("prompt_eval_count") or 0,
                        completion_tokens=body.get("eval_count") or 0,
                    )
                return result
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    if tracker is not None:
                        tracker.retries += 1
                    sleep(1.0)
                    continue
                raise LLMError(
                    f"Ollama timed out after {int(timeout)}s for {model}.",
                    code="timeout",
                    provider="ollama",
                ) from exc
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
                raise LLMError(
                    "Ollama unavailable, timed out or returned invalid output. Check ollama list for "
                    + model,
                    code="unavailable",
                    provider="ollama",
                ) from exc
        raise LLMError(
            f"Ollama unavailable for {model}", code="unavailable", provider="ollama"
        ) from last_exc


def _groq_chat(
    model: str,
    system: str,
    payload: dict,
    num_predict: int,
    settings: Settings,
    cloud_consent: bool,
    tracker: UsageTracker | None,
) -> dict:
    if not cloud_consent:
        raise LLMError(
            "Explicit cloud-processing consent is required before sending document excerpts to Groq Cloud.",
            code="consent_required",
            provider="groq",
        )
    api_key = settings.groq_api_key.strip()
    if not api_key:
        raise LLMError(
            "GROQ_API_KEY is not configured on the server. Add it to .env or switch to Local Ollama.",
            code="missing_key",
            provider="groq",
        )
    if tracker is not None:
        tracker.check_budget()

    url = f"{settings.groq_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    max_completion = max(int(num_predict * 4), 900)
    body: dict = {
        "model": model,
        "temperature": 0,
        "max_completion_tokens": max_completion,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system + "\nReturn valid JSON only."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
        body["reasoning_format"] = "parsed"

    timeout = float(settings.llm_request_timeout)
    max_attempts = 1 + settings.llm_max_retries

    for attempt in range(max_attempts):
        try:
            response = httpx.post(
                url,
                headers=headers,
                json=body,
                timeout=timeout,
                trust_env=False,
            )
            rate_info = _parse_rate_headers(response.headers)

            if response.status_code == 429:
                retry_after = _parse_retry_after(response.headers)
                if (
                    attempt + 1 < max_attempts
                    and (retry_after is None or retry_after <= 8.0)
                ):
                    if tracker is not None:
                        tracker.retries += 1
                    sleep(min(retry_after if retry_after is not None else 2.0, 5.0))
                    continue
                raise LLMError(
                    "Groq Cloud rate limit or free-tier quota reached. Wait briefly or switch to Local Ollama.",
                    code="quota_exhausted",
                    provider="groq",
                    retry_after=retry_after,
                    quota_exhausted=True,
                )

            if response.status_code in (401, 403):
                raise LLMError(
                    "Groq Cloud authentication failed. Verify GROQ_API_KEY in server configuration.",
                    code="auth_error",
                    provider="groq",
                )

            if response.status_code == 400 and (
                "reasoning_format" in body or "reasoning_effort" in body
            ):
                # Retry once without optional reasoning hints if model rejects them
                body.pop("reasoning_format", None)
                body.pop("reasoning_effort", None)
                response = httpx.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=timeout,
                    trust_env=False,
                )
                rate_info = _parse_rate_headers(response.headers)

            if response.status_code >= 500 and attempt + 1 < max_attempts:
                if tracker is not None:
                    tracker.retries += 1
                sleep(1.5)
                continue

            response.raise_for_status()
            data = response.json()
            usage = data.get("usage") or {}
            if tracker is not None:
                tracker.record(
                    prompt_tokens=usage.get("prompt_tokens") or 0,
                    completion_tokens=usage.get("completion_tokens") or 0,
                    total_tokens=usage.get("total_tokens") or 0,
                    rate_limit=rate_info,
                )
            choices = data.get("choices") or []
            content = (choices[0].get("message") or {}).get("content", "") if choices else ""
            return _extract_json_dict(content)
        except LLMError:
            raise
        except httpx.TimeoutException as exc:
            if attempt + 1 < max_attempts:
                if tracker is not None:
                    tracker.retries += 1
                sleep(1.0)
                continue
            raise LLMError(
                f"Groq Cloud request timed out after {int(timeout)}s.",
                code="timeout",
                provider="groq",
            ) from exc
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
            raise LLMError(
                f"Groq Cloud unavailable or returned invalid output for {model}.",
                code="unavailable",
                provider="groq",
            ) from exc

    raise LLMError(
        f"Groq Cloud request failed for {model}.",
        code="unavailable",
        provider="groq",
    )


def chat_completion(
    model: str,
    system: str,
    payload: dict,
    num_predict: int = 180,
    *,
    provider: str | None = None,
    cloud_consent: bool | None = None,
) -> dict:
    """Execute a structured JSON chat completion using Ollama or Groq without mixing providers."""
    ctx = current_context()
    settings = Settings()
    resolved_provider = infer_provider(
        model=model,
        explicit_provider=provider or ctx.provider,
    )
    resolved_model = resolve_model(resolved_provider, model or ctx.model)
    consent = ctx.cloud_consent if cloud_consent is None else cloud_consent
    tracker = ctx.tracker

    if resolved_provider == "groq":
        return _groq_chat(
            resolved_model, system, payload, num_predict, settings, consent, tracker
        )
    return _ollama_chat(
        resolved_model, system, payload, num_predict, settings, tracker
    )


def clear_status_cache() -> None:
    global _groq_models_cache
    with _status_cache_lock:
        _groq_models_cache = (0.0, [], None)


def provider_status(verify_remote: bool = False) -> dict:
    """Expose non-sensitive provider availability and model metadata for the frontend."""
    global _groq_models_cache
    settings = Settings()

    ollama_available = False
    ollama_models = list(OLLAMA_MODELS)
    try:
        res = httpx.get(
            f"{settings.ollama_url.rstrip('/')}/api/tags",
            timeout=2.0,
            trust_env=False,
        )
        if res.status_code == 200:
            ollama_available = True
            installed = [
                m.get("name")
                for m in (res.json().get("models") or [])
                if isinstance(m, dict) and m.get("name")
            ]
            for name in installed:
                if name not in ollama_models:
                    ollama_models.append(name)
    except Exception:
        ollama_available = False

    groq_configured = bool(settings.groq_api_key.strip())
    verified_models: list[str] | None = None
    groq_error: str | None = None

    if groq_configured and verify_remote:
        now = monotonic()
        with _status_cache_lock:
            ts, cached_models, cached_err = _groq_models_cache
            if ts > 0 and (now - ts) < 60.0:
                verified_models = cached_models
                groq_error = cached_err
        if verified_models is None and groq_error is None:
            try:
                res = httpx.get(
                    f"{settings.groq_base_url.rstrip('/')}/models",
                    headers={"Authorization": f"Bearer {settings.groq_api_key.strip()}"},
                    timeout=5.0,
                    trust_env=False,
                )
                if res.status_code == 200:
                    verified_models = [
                        m.get("id")
                        for m in (res.json().get("data") or [])
                        if isinstance(m, dict) and m.get("id")
                    ]
                elif res.status_code in (401, 403):
                    groq_error = "Configured Groq API key was rejected."
                elif res.status_code == 429:
                    groq_error = "Groq API rate limit reached while verifying models."
                else:
                    groq_error = f"Groq API returned HTTP {res.status_code}."
            except Exception:
                groq_error = "Unable to reach Groq Cloud API."
            with _status_cache_lock:
                _groq_models_cache = (monotonic(), verified_models or [], groq_error)

    return {
        "default_provider": settings.llm_provider,
        "request_timeout_s": settings.llm_request_timeout,
        "max_retries": settings.llm_max_retries,
        "providers": {
            "ollama": {
                "id": "ollama",
                "label": "Local Ollama",
                "description": "Documents and queries stay 100% local on this machine.",
                "local_only": True,
                "available": ollama_available,
                "default_model": settings.ollama_model,
                "models": ollama_models,
            },
            "groq": {
                "id": "groq",
                "label": "Groq Cloud",
                "description": "Sends only selected relevant excerpts and the question to Groq's external API.",
                "local_only": False,
                "configured": groq_configured,
                "requires_consent": True,
                "default_model": settings.groq_model,
                "models": list(GROQ_MODELS),
                "verified_models": verified_models,
                "error": groq_error,
                "limits": {
                    "max_requests_per_run": settings.groq_max_requests_per_run,
                    "max_tokens_per_run": settings.groq_max_tokens_per_run,
                },
            },
        },
    }
