"""Environment-overridable application and pipeline settings."""

import os
from datetime import date
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


def _load_dotenv(dotenv_path: Optional[Path] = None) -> None:
    if os.getenv("BOND_TRADE_EXTRACTOR_TESTING") == "1":
        return
    load_dotenv(
        dotenv_path or Path.cwd() / ".env",
        override=False,
    )


_load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///bond_deals.db")


def _list_setting(name: str, default: List[str]) -> List[str]:
    value = os.getenv(name)
    if value is None:
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


def _bool_setting(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def _int_setting(name: str, default: int, minimum: int = 0) -> int:
    value = os.getenv(name)
    result = default if value is None else int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


OWN_SENDER_NAMES = _list_setting("OWN_SENDER_NAMES", [])
SENDER_HASH_SALT = "fintech-sender-id-hash-v1"
DAY_FIRST_DEFAULT = _bool_setting("DAY_FIRST_DEFAULT", True)
GAP_MINUTES = _int_setting("GAP_MINUTES", 15)

_max_contexts = os.getenv("MAX_CONTEXTS", "none").strip().lower()
MAX_CONTEXTS: Optional[int] = (
    None if _max_contexts == "none" else int(_max_contexts)
)
if MAX_CONTEXTS is not None and MAX_CONTEXTS < 1:
    raise ValueError("MAX_CONTEXTS must be at least 1 or 'none'")
UPLOAD_SESSION_TTL_SECONDS = _int_setting(
    "UPLOAD_SESSION_TTL_SECONDS",
    3600,
    minimum=1,
)
USE_DEAL_STACKS = _bool_setting("USE_DEAL_STACKS", True)

MODEL_NAME = os.getenv("MODEL_NAME", "gemma4:31b-cloud")
LLM_RETRIES = _int_setting("LLM_RETRIES", 1)
OLLAMA_NUM_CTX = _int_setting("OLLAMA_NUM_CTX", 8192, minimum=1)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_API_KEY = os.getenv("LLM_API_KEY")
if not LLM_API_KEY and LLM_PROVIDER == "groq":
    LLM_API_KEY = os.getenv("GROQ_API_KEY")
elif not LLM_API_KEY and LLM_PROVIDER == "gemini":
    LLM_API_KEY = os.getenv("GEMINI_API_KEY")
_default_llm_base_url = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}.get(LLM_PROVIDER)
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or _default_llm_base_url
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
if LLM_TIMEOUT_SECONDS <= 0:
    raise ValueError("LLM_TIMEOUT_SECONDS must be greater than 0")
LLM_CONCURRENCY = _int_setting("LLM_CONCURRENCY", 1, minimum=1)
LLM_MAX_RATE_LIMIT_RETRIES = _int_setting(
    "LLM_MAX_RATE_LIMIT_RETRIES", 3
)
LLM_MAX_OUTPUT_TOKENS = _int_setting("LLM_MAX_OUTPUT_TOKENS", 4000, minimum=1)
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip().lower()
if LLM_REASONING_EFFORT not in {"low", "medium", "high"}:
    raise ValueError("LLM_REASONING_EFFORT must be low, medium, or high")
LLM_MAX_TPM = _int_setting("LLM_MAX_TPM", 0)
PROMPT_EXAMPLES_LEAN = _bool_setting("PROMPT_EXAMPLES_LEAN", True)
HOSTED_LLM_REQUIRE_CONFIRM = _bool_setting("HOSTED_LLM_REQUIRE_CONFIRM", True)
ALLOW_HOSTED_LLM = _bool_setting("ALLOW_HOSTED_LLM", True)

MARKET_HOLIDAYS = _list_setting("MARKET_HOLIDAYS", [])
for holiday in MARKET_HOLIDAYS:
    date.fromisoformat(holiday)

PII_MASKING_ENABLED = _bool_setting("PII_MASKING_ENABLED", True)
MASK_PERSON_NAMES = _bool_setting("MASK_PERSON_NAMES", False)
RELEVANCE_THRESHOLD = _int_setting("RELEVANCE_THRESHOLD", 3)
REVIEW_CONFIDENCE_THRESHOLD = float(
    os.getenv("REVIEW_CONFIDENCE_THRESHOLD", "0.7")
)
if not 0.0 <= REVIEW_CONFIDENCE_THRESHOLD <= 1.0:
    raise ValueError("REVIEW_CONFIDENCE_THRESHOLD must be between 0 and 1")

# Dynamic Deal Stacking Thresholds
STACK_HIGH_CONFIDENCE_THRESHOLD = float(
    os.getenv("STACK_HIGH_CONFIDENCE_THRESHOLD", "0.65")
)
if not 0.0 <= STACK_HIGH_CONFIDENCE_THRESHOLD <= 1.0:
    raise ValueError("STACK_HIGH_CONFIDENCE_THRESHOLD must be between 0 and 1")

STACK_NEW_NEGOTIATION_THRESHOLD = float(
    os.getenv("STACK_NEW_NEGOTIATION_THRESHOLD", "0.30")
)
if not 0.0 <= STACK_NEW_NEGOTIATION_THRESHOLD <= 1.0:
    raise ValueError("STACK_NEW_NEGOTIATION_THRESHOLD must be between 0 and 1")

STACK_AMBIGUITY_DELTA_THRESHOLD = float(
    os.getenv("STACK_AMBIGUITY_DELTA_THRESHOLD", "0.15")
)
if not 0.0 <= STACK_AMBIGUITY_DELTA_THRESHOLD <= 1.0:
    raise ValueError("STACK_AMBIGUITY_DELTA_THRESHOLD must be between 0 and 1")

STACK_TIME_DECAY_HOURS = float(
    os.getenv("STACK_TIME_DECAY_HOURS", "4.0")
)
if STACK_TIME_DECAY_HOURS <= 0.0:
    raise ValueError("STACK_TIME_DECAY_HOURS must be greater than 0")
STACK_POST_SEAL_MINUTES = _int_setting(
    "STACK_POST_SEAL_MINUTES",
    10,
    minimum=1,
)

ALLOWED_ORIGINS = _list_setting(
    "ALLOWED_ORIGINS",
    [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
)
MODEL_CONTEXT_LENGTH_FALLBACK = _int_setting(
    "MODEL_CONTEXT_LENGTH_FALLBACK", 262144, minimum=1
)

BOND_REFERENCE_CSV = Path(
    os.getenv(
        "BOND_REFERENCE_CSV",
        str(Path(__file__).resolve().parent / "ISIN_DETAILS.csv"),
    )
)
_government_reference_path = os.getenv("GOVT_SECURITIES_CSV")
GOVT_SECURITIES_CSV = (
    Path(_government_reference_path)
    if _government_reference_path and _government_reference_path.strip()
    else None
)
