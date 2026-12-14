"""Provider adapters for extraction and provider health checks."""

import inspect
import ipaddress
import json
import logging
import math
import os
import random
import threading
import time
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import Any, Callable, Deque, Dict, Optional, Tuple
from urllib.parse import urlparse

from langchain_ollama import ChatOllama
from openai import OpenAI

from . import config

logger = logging.getLogger(__name__)
HOSTED_PROVIDERS = {"groq", "gemini", "openai_compatible"}
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class RequestTooLargeError(RuntimeError):
    """Raised when a single estimated request exceeds the configured TPM budget."""


class _TokenRateLimiter:
    def __init__(
        self,
        max_tpm: int,
        max_output_tokens: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_tpm = max_tpm
        self.max_output_tokens = max_output_tokens
        self._clock = clock
        self._sleep = sleep
        self._requests: Deque[Tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, prompt: str) -> None:
        if self.max_tpm <= 0:
            return

        estimated_tokens = math.ceil(len(prompt) / 4) + self.max_output_tokens
        if estimated_tokens > self.max_tpm:
            raise RequestTooLargeError(
                "The conversation exceeds the provider's per-request or "
                "per-minute token limit."
            )

        with self._lock:
            while True:
                now = self._clock()
                while self._requests and now - self._requests[0][0] >= 60:
                    self._requests.popleft()
                used_tokens = sum(tokens for _, tokens in self._requests)
                if used_tokens + estimated_tokens <= self.max_tpm:
                    self._requests.append((now, estimated_tokens))
                    return

                wait_seconds = max(
                    0.0,
                    self._requests[0][0] + 60 - now,
                )
                self._sleep(wait_seconds)


def validate_provider_config() -> None:
    provider = config.LLM_PROVIDER
    if provider not in {"ollama", *HOSTED_PROVIDERS}:
        raise ValueError(
            "LLM_PROVIDER must be ollama, groq, gemini, or openai_compatible"
        )
    if provider in HOSTED_PROVIDERS and not config.LLM_API_KEY:
        key_hint = (
            "LLM_API_KEY or GROQ_API_KEY"
            if provider == "groq"
            else "LLM_API_KEY or GEMINI_API_KEY"
            if provider == "gemini"
            else "LLM_API_KEY"
        )
        raise ValueError(
            f"LLM_API_KEY is required for hosted provider '{provider}'. "
            f"Set {key_hint}."
        )
    if provider == "openai_compatible" and not config.LLM_BASE_URL:
        raise ValueError(
            "LLM_BASE_URL is required for provider 'openai_compatible'."
        )


def _ollama_timeout_kwargs() -> Dict[str, Any]:
    parameters = inspect.signature(ChatOllama).parameters
    if "timeout" in parameters:
        return {"timeout": config.LLM_TIMEOUT_SECONDS}
    for parameter in ("client_kwargs", "sync_client_kwargs"):
        if parameter in parameters:
            return {parameter: {"timeout": config.LLM_TIMEOUT_SECONDS}}
    raise RuntimeError(
        "The installed langchain-ollama version does not support request timeouts."
    )


def _response_usage(usage: Any) -> Dict[str, int]:
    def value(source: Any, key: str) -> int:
        if isinstance(source, dict):
            return int(source.get(key) or 0)
        return int(getattr(source, key, 0) or 0)

    prompt_tokens = value(usage, "prompt_tokens")
    completion_tokens = value(usage, "completion_tokens")
    details = (
        usage.get("completion_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "completion_tokens_details", None)
    )
    reasoning_tokens = value(details, "reasoning_tokens")
    total_tokens = value(usage, "total_tokens") or (
        prompt_tokens + completion_tokens
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _accepts_keyword_argument(function: Callable[..., Any], name: str) -> bool:
    try:
        return name in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


class LLMClientAdapter:
    def __init__(self, client: Any, provider: str, model: str) -> None:
        self._client = client
        self.provider = provider
        self.model = model
        self._semaphore = threading.BoundedSemaphore(config.LLM_CONCURRENCY)
        self._limiter = _TokenRateLimiter(
            config.LLM_MAX_TPM if provider in HOSTED_PROVIDERS else 0,
            config.LLM_MAX_OUTPUT_TOKENS,
        )

    def invoke(self, prompt: str) -> Tuple[str, Dict[str, int]]:
        with self._semaphore:
            if self.provider == "ollama":
                response = self._client.invoke(prompt)
                content = getattr(response, "content", response)
                usage = getattr(response, "usage_metadata", None) or {}
                metadata = getattr(response, "response_metadata", None) or {}
                normalized_usage = _response_usage({
                    "prompt_tokens": usage.get(
                        "input_tokens",
                        metadata.get("prompt_eval_count", 0),
                    ),
                    "completion_tokens": usage.get(
                        "output_tokens",
                        metadata.get("eval_count", 0),
                    ),
                    "total_tokens": usage.get("total_tokens", 0),
                })
            else:
                self._limiter.acquire(prompt)
                arguments: Dict[str, Any] = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "max_completion_tokens": config.LLM_MAX_OUTPUT_TOKENS,
                }
                create_completion = self._client.chat.completions.create
                if (
                    self.provider == "groq"
                    and self.model in {
                        "openai/gpt-oss-20b",
                        "openai/gpt-oss-120b",
                    }
                ):
                    if _accepts_keyword_argument(
                        create_completion,
                        "reasoning_effort",
                    ):
                        arguments["reasoning_effort"] = (
                            config.LLM_REASONING_EFFORT
                        )
                    else:
                        arguments["extra_body"] = {
                            "reasoning_effort": config.LLM_REASONING_EFFORT,
                        }
                response = create_completion(**arguments)
                choice = response.choices[0] if response.choices else None
                content = (
                    getattr(getattr(choice, "message", None), "content", None)
                    if choice is not None
                    else None
                )
                normalized_usage = _response_usage(
                    getattr(response, "usage", None)
                )

        text = content if isinstance(content, str) else (
            json.dumps(content, ensure_ascii=False, default=str)
            if content is not None
            else ""
        )
        return text, normalized_usage


def _build_client(
    ollama_schema: Optional[Dict[str, Any]],
    model: str,
) -> LLMClientAdapter:
    validate_provider_config()
    provider = config.LLM_PROVIDER
    if provider == "ollama":
        parameters: Dict[str, Any] = {
            "model": model,
            "format": ollama_schema,
            "temperature": 0.0,
            "num_ctx": config.OLLAMA_NUM_CTX,
        }
        parameters.update(_ollama_timeout_kwargs())
        return LLMClientAdapter(ChatOllama(**parameters), provider, model)

    base_url = config.LLM_BASE_URL
    if provider == "groq" and not base_url:
        base_url = "https://api.groq.com/openai/v1"
    elif provider == "gemini" and not base_url:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    client = OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=base_url,
        timeout=config.LLM_TIMEOUT_SECONDS,
        max_retries=0,
    )
    return LLMClientAdapter(client, provider, model)


@lru_cache(maxsize=4)
def _cached_client(schema_json: str, model: str) -> LLMClientAdapter:
    schema = json.loads(schema_json) if schema_json else None
    return _build_client(schema, model)


def get_llm_client(
    ollama_schema: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
) -> LLMClientAdapter:
    """Return a cached provider adapter; callers may pass Ollama's JSON schema."""
    schema_json = (
        json.dumps(ollama_schema, sort_keys=True, separators=(",", ":"))
        if ollama_schema is not None
        else ""
    )
    return _cached_client(schema_json, model or config.MODEL_NAME)


def base_url_host() -> str:
    if config.LLM_PROVIDER == "ollama":
        url = os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_URL)
    else:
        url = config.LLM_BASE_URL or ""
    return urlparse(url).hostname or "unknown"


def is_remote_provider() -> bool:
    if config.LLM_PROVIDER != "ollama":
        return True

    host = base_url_host().rstrip(".").casefold()
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:
        return True


def error_status_code(error: Exception) -> Optional[int]:
    status_code = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    try:
        return int(status_code) if status_code is not None else None
    except (TypeError, ValueError):
        return None


def retry_after_seconds(error: Exception) -> Optional[float]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    value = headers.get("Retry-After") or headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(
                0.0,
                (retry_at - datetime.now(timezone.utc)).total_seconds(),
            )
        except (TypeError, ValueError, OverflowError):
            return None


def error_category(error: Exception) -> str:
    status_code = error_status_code(error)
    message = str(error).lower()
    if status_code == 429:
        return "rate_limited"
    if (
        status_code == 413
        or "request too large" in message
        or "token limit" in message
        or isinstance(error, RequestTooLargeError)
    ):
        return "request_too_large"
    if status_code in {401, 402, 403}:
        return "provider_auth_or_billing"
    error_name = type(error).__name__.lower()
    if isinstance(error, TimeoutError) or "timeout" in error_name:
        return "timeout"
    if is_connection_error(error):
        return "provider_error"
    return "provider_error"


def is_connection_error(error: Exception) -> bool:
    error_name = type(error).__name__.lower()
    message = str(error).lower()
    return (
        isinstance(error, ConnectionError)
        or any(part in error_name for part in ("connection", "connecterror"))
        or any(
            phrase in message
            for phrase in ("connection error", "connection refused", "failed to connect")
        )
    )


def rate_limit_backoff(retry_number: int) -> float:
    return random.uniform(0.0, min(30.0, 2**retry_number))

