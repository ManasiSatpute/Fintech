"""
FastAPI application for Bond Trade Extraction.
Connects the Chat-style UI to the Python backend with:
- /upload
- /extract/{upload_id}
- /deals/{upload_id}/{deal_index}
- /deals/{upload_id}/{deal_index}/review
- /store/{upload_id}
- /data
- /samples
- /load-sample/{filename}
"""

import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictInt
from starlette.concurrency import run_in_threadpool

from . import config
from . import llm_client
from . import pipeline
from . import privacy
from . import storage
from .stack_contexts import build_contexts_from_stacks
from .bond_matching import BondMatchResult
from .bond_reference import (
    BondReferenceError,
    get_bond_reference_index,
    get_government_securities_reference_index,
)
from .bond_identification import identification_summary

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
SAMPLE_DIR = PROJECT_ROOT / "testFiles"
STATIC_DIR = PACKAGE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage.init_db()
    if config.ALLOW_HOSTED_LLM or not llm_client.is_remote_provider():
        llm_client.validate_provider_config()
    logger.info(
        "LLM provider configured provider=%s model=%s base_url_host=%s",
        config.LLM_PROVIDER,
        config.MODEL_NAME,
        llm_client.base_url_host(),
    )
    yield


app = FastAPI(
    title="Bond Trade Extraction App",
    version="1.0.0",
    lifespan=lifespan,
)


def _decode_uploaded_chat(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return content.decode("utf-16")
        except UnicodeDecodeError:
            return content.decode("utf-8", errors="replace")
    if content.startswith(b"\xef\xbb\xbf"):
        return content.decode("utf-8-sig", errors="replace")

    sample = content[:512]
    even_bytes = sample[0::2]
    odd_bytes = sample[1::2]
    even_null_ratio = even_bytes.count(0) / max(len(even_bytes), 1)
    odd_null_ratio = odd_bytes.count(0) / max(len(odd_bytes), 1)
    if odd_null_ratio > 0.3 and even_null_ratio < 0.1:
        try:
            return content.decode("utf-16-le")
        except UnicodeDecodeError:
            return content.decode("utf-8", errors="replace")
    if even_null_ratio > 0.3 and odd_null_ratio < 0.1:
        try:
            return content.decode("utf-16-be")
        except UnicodeDecodeError:
            return content.decode("utf-8", errors="replace")
    return content.decode("utf-8", errors="replace")


@app.get("/llm/health")
async def llm_health():
    started_at = time.monotonic()
    usage = {}
    if not config.ALLOW_HOSTED_LLM and llm_client.is_remote_provider():
        ok = False
        error_category = "hosted_llm_disabled"
    else:
        try:
            llm_client.validate_provider_config()
            client = llm_client.get_llm_client()
            _, usage = await run_in_threadpool(
                client.invoke,
                'Return exactly one JSON object: {"ok":true}',
            )
            ok = True
            error_category = None
        except Exception as error:
            ok = False
            error_category = llm_client.error_category(error)
    logger.info(
        "LLM call complete context_id=%s prompt_tokens=%d "
        "completion_tokens=%d reasoning_tokens=%d latency_seconds=%.3f",
        "llm-health",
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        usage.get("reasoning_tokens", 0),
        time.monotonic() - started_at,
    )
    return {
        "provider": config.LLM_PROVIDER,
        "model": config.MODEL_NAME,
        "base_url_host": llm_client.base_url_host(),
        "ok": ok,
        "latency_seconds": time.monotonic() - started_at,
        "error_category": error_category,
    }


@app.get("/llm/notice")
def llm_notice():
    remote = llm_client.is_remote_provider()
    return {
        "provider": config.LLM_PROVIDER,
        "provider_host": llm_client.base_url_host(),
        "remote": remote,
        "require_confirmation": (
            remote and config.HOSTED_LLM_REQUIRE_CONFIRM
        ),
        "allowed": config.ALLOW_HOSTED_LLM,
    }


class _ContextExtractionFailure(RuntimeError):
    def __init__(self, error_category: str, correlation_id: str) -> None:
        super().__init__("Context extraction failed.")
        self.error_category = error_category
        self.correlation_id = correlation_id


class DealEditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issuer_text: Optional[str] = None
    isin_text: Optional[str] = None
    maturity_text: Optional[str] = None
    coupon_rate: Optional[float] = None
    credit_rating: Optional[str] = None
    quantity_text: Optional[str] = None
    ytm: Optional[Union[float, str]] = None
    price: Optional[float] = None
    settlement_text: Optional[str] = None
    owner_side: Optional[Literal["BUY", "SELL", "UNKNOWN"]] = None
    buyer_text: Optional[str] = None
    seller_text: Optional[str] = None
    status: Optional[Literal["PENDING", "CONCLUDED", "REJECTED"]] = None


class ReviewStateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal["reviewed", "rejected", "not_reviewed"]


class StoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verified_indices: Optional[List[StrictInt]] = None


app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session cache for uploads
UPLOAD_SESSIONS: Dict[str, Dict[str, Any]] = {}
_SESSION_LOCK = threading.RLock()


def _prune_expired_upload_sessions(now: float) -> None:
    with _SESSION_LOCK:
        expired_ids = [
            key
            for key, session in UPLOAD_SESSIONS.items()
            if now - session.get("_created_monotonic", 0)
            >= config.UPLOAD_SESSION_TTL_SECONDS
        ]
        for expired_id in expired_ids:
            del UPLOAD_SESSIONS[expired_id]


def _store_upload_session(upload_id: str, session: Dict[str, Any]) -> None:
    now = time.monotonic()
    with _SESSION_LOCK:
        _prune_expired_upload_sessions(now)
        session["_created_monotonic"] = now
        UPLOAD_SESSIONS[upload_id] = session


def _get_upload_session(upload_id: str) -> Optional[Dict[str, Any]]:
    now = time.monotonic()
    with _SESSION_LOCK:
        _prune_expired_upload_sessions(now)
        return UPLOAD_SESSIONS.get(upload_id)


def _deal_position(extractions: List[Dict[str, Any]], deal_index: int) -> Optional[int]:
    return next(
        (
            position
            for position, deal in enumerate(extractions)
            if deal.get("deal_index") == deal_index
        ),
        None,
    )


@app.get("/")
def get_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Step 1 & 2: Receive WhatsApp .txt or .json export, parse raw messages,
    return parsed messages immediately to frontend (Step 3).
    """
    try:
        content_bytes = await file.read()
        raw_text = _decode_uploaded_chat(content_bytes)
    except Exception:
        logger.exception("Failed to read uploaded file")
        raise HTTPException(status_code=400, detail="Failed to read uploaded file.")

    upload_id = str(uuid.uuid4())
    source_hash = hashlib.sha256(content_bytes).hexdigest()
    filename = file.filename or "chat_export.txt"

    parsed_messages, parse_report = pipeline.parse_raw_chat_content(
        raw_text,
        chat_id=source_hash,
        return_report=True,
    )

    _store_upload_session(upload_id, {
        "upload_id": upload_id,
        "filename": filename,
        "source_hash": source_hash,
        "raw_text": raw_text,
        "parsed_messages": parsed_messages,
        "parse_report": parse_report,
        "extractions": [],
        "token_usage": {},
        "context_window": {},
        "context_message_maps": {},
        "prompt_version": pipeline.get_prompt_version(),
        "model_name": pipeline.MODEL_NAME,
    })

    return {
        "upload_id": upload_id,
        "filename": filename,
        "parsed_count": len(parsed_messages),
        "parse_report": parse_report,
        "messages": [
            {
                "message_id": m["message_id"],
                "sender": m["sender"],
                "timestamp": m["timestamp"],
                "message_text": m["message_text"],
                "group_name": m.get("group_name", "Default"),
            }
            for m in parsed_messages
        ],
    }


@app.post("/extract/{upload_id}")
async def extract_trades(upload_id: str):
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail=(
                "Upload session expired or was not found. "
                "Please upload the file again."
            ),
        )

    if not config.ALLOW_HOSTED_LLM and llm_client.is_remote_provider():
        raise HTTPException(
            status_code=403,
            detail=(
                "Remote LLM use is disabled by ALLOW_HOSTED_LLM=false."
            ),
        )

    current_job = session.get("extraction_job")
    if current_job:
        return {
            "job_id": current_job["job_id"],
            "contexts_total": current_job["contexts_total"],
        }

    usable_stack_messages = [
        message
        for message in session["parsed_messages"]
        if isinstance(message.get("dt"), datetime)
        and message.get("message_id")
        and message.get("message_text") is not None
    ]
    if config.USE_DEAL_STACKS and usable_stack_messages:
        contexts, unassigned_messages = build_contexts_from_stacks(
            session["parsed_messages"]
        )
        selected_contexts = [
            context
            for context in contexts
            if pipeline.has_trade_signal(context["messages"])
        ]
        skipped_low_relevance = [
            context
            for context in contexts
            if not pipeline.has_trade_signal(context["messages"])
        ]
    else:
        contexts, skipped_low_relevance = pipeline.group_into_trade_contexts(
            session["parsed_messages"],
            return_skipped=True,
        )
        selected_contexts = contexts
        unassigned_messages = []
    selected_contexts = sorted(
        selected_contexts,
        key=lambda context: str(context.get("start") or context.get("context_id")),
    )

    contexts_total = len(selected_contexts)
    job = {
        "job_id": str(uuid.uuid4()),
        "state": "running",
        "contexts_total": contexts_total,
        "contexts_done": 0,
        "contexts_failed": 0,
        "skipped": len(skipped_low_relevance),
        "context_errors": [],
        "started_monotonic": time.monotonic(),
        "cancel_requested": False,
    }
    session["extraction_job"] = job
    session["_extraction_task"] = asyncio.create_task(
        _run_extraction_job(
            upload_id,
            session,
            job,
            contexts,
            selected_contexts,
            skipped_low_relevance,
            0,
        )
    )
    session["unassigned_messages"] = unassigned_messages
    return {
        "job_id": job["job_id"],
        "contexts_total": job["contexts_total"],
    }


@app.get("/extract/{upload_id}/progress")
async def extraction_progress(upload_id: str):
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail=(
                "Upload session expired or was not found. "
                "Please upload the file again."
            ),
        )
    job = session.get("extraction_job")
    if not job:
        raise HTTPException(status_code=404, detail="No extraction job was started.")

    state = job["state"]
    payload = {
        "state": state,
        "contexts_total": job["contexts_total"],
        "contexts_done": job["contexts_done"],
        "contexts_failed": job["contexts_failed"],
        "skipped": job["skipped"],
        "elapsed_seconds": round(
            job.get("elapsed_seconds")
            if state in {"done", "failed", "cancelled"}
            else time.monotonic() - job["started_monotonic"],
            3,
        ),
        "context_errors": job["context_errors"],
        "no_progress_timeout_seconds": config.LLM_TIMEOUT_SECONDS + 30,
    }
    if state == "done":
        payload["result"] = job["result"]
    if state == "failed":
        payload["error"] = job.get("error", "Extraction job failed.")
    return payload


@app.post("/extract/{upload_id}/cancel")
async def cancel_extraction(upload_id: str):
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail=(
                "Upload session expired or was not found. "
                "Please upload the file again."
            ),
        )
    job = session.get("extraction_job")
    if not job:
        raise HTTPException(status_code=404, detail="No extraction job was started.")
    if job["state"] == "running":
        job["cancel_requested"] = True
    return {
        "job_id": job["job_id"],
        "state": job["state"],
        "cancel_requested": job["cancel_requested"],
    }


def _validate_and_identify_deal(
    deal: Dict[str, Any],
    parsed_messages: List[Dict[str, Any]],
    message_number_map: Dict[str, str],
    reference_index: Any,
    reference_error: Optional[str],
    context_snippet: Optional[str] = None,
    message_datetime: Optional[datetime] = None,
    stack_status_hint: Optional[str] = None,
    stack_events: Optional[List[Dict[str, Any]]] = None,
    government_reference_index: Any = None,
) -> tuple[Dict[str, Any], BondMatchResult]:
    validation_kwargs: Dict[str, Any] = {
        "context_snippet": context_snippet,
        "message_datetime": message_datetime,
    }
    if stack_status_hint is not None:
        validation_kwargs["stack_status_hint"] = stack_status_hint
    if stack_events:
        validation_kwargs["stack_events"] = stack_events
    validate_target = getattr(pipeline.validate_extraction, "side_effect", None)
    validate_fn = (
        validate_target if callable(validate_target) else pipeline.validate_extraction
    )
    validate_params = inspect.signature(validate_fn).parameters
    if "message_number_map" in validate_params:
        validation_kwargs["message_number_map"] = message_number_map
    deal_input = {
        field: value
        for field, value in deal.items()
        if field in pipeline.DealExtraction.model_fields
    }
    validated = pipeline.validate_extraction(deal_input, **validation_kwargs)
    for field, value in deal.items():
        if field not in pipeline.DealExtraction.model_fields:
            validated.setdefault(field, value)
    match_result = pipeline.identify_extracted_bond(
        validated,
        parsed_messages,
        message_number_map,
        reference_index,
        reference_error,
        government_reference_index,
    )
    validated["identification"] = identification_summary(match_result)
    review_reasons, summary_needs_review = pipeline.compute_deal_review_summary(
        validated,
        validated["identification"],
    )
    validated["review_reasons"] = review_reasons
    validated["needs_review"] = bool(
        validated.get("needs_review") or summary_needs_review
    )
    return validated, match_result


async def _process_extraction_context(
    ctx: Dict[str, Any],
    parsed_messages: List[Dict[str, Any]],
    reference_index: Any,
    reference_error: Optional[str],
    government_reference_index: Any = None,
) -> Dict[str, Any]:
    extraction_result: Dict[str, Any] = {}
    tokens: Dict[str, int] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }
    extractions: List[Dict[str, Any]] = []
    identification_results: List[Optional[BondMatchResult]] = []
    try:
        extraction_result, tokens = await run_in_threadpool(
            pipeline.call_llm_extraction,
            ctx["snippet_text"],
            context_id=ctx["context_id"],
        )
        if extraction_result.get("extraction_failed"):
            raise _ContextExtractionFailure(
                error_category=extraction_result.get("error_category")
                or "model_extraction_failed",
                correlation_id=extraction_result.get("correlation_id")
                or str(uuid.uuid4()),
            )

        context_datetime = max(
            (
                message["dt"]
                for message in ctx["messages"]
                if isinstance(message.get("dt"), datetime)
            ),
            default=None,
        )
        for deal in extraction_result.get("deals", []):
            if not isinstance(deal, dict):
                raise ValueError("Model returned a non-object deal")
            validated_deal = dict(deal)
            validated_deal.update({
                "context_id": ctx["context_id"],
                "chat_key": ctx["chat_key"],
                "chat_name": ctx["chat_name"],
                "chat_type": ctx["chat_type"],
                "message_ids": ctx["message_ids"],
                "group_name": ctx.get("group_name", "Default"),
                "message_indices": ctx["message_indices"],
                "message_number_map": ctx["message_number_map"],
                "snippet_text": ctx["snippet_text"],
                "stack_id": ctx.get("stack_id"),
                "source_context_id": ctx["context_id"],
                "source_stack_id": ctx.get("stack_id"),
                "source_timestamp": (
                    context_datetime.isoformat() if context_datetime is not None else None
                ),
                "stack_status_hint": ctx.get("stack_status_hint"),
                "stack_events": ctx.get("stack_events", []),
            })
            validated_deal, match_result = _validate_and_identify_deal(
                validated_deal,
                parsed_messages,
                ctx["message_number_map"],
                reference_index,
                reference_error,
                context_snippet=ctx["snippet_text"],
                message_datetime=context_datetime,
                stack_status_hint=ctx.get("stack_status_hint"),
                stack_events=ctx.get("stack_events"),
                government_reference_index=government_reference_index,
            )
            if validated_deal.get("extraction_failed"):
                validated_deal.pop("raw_text", None)
                validated_deal["error"] = "A model deal could not be validated."
                validated_deal["error_category"] = "invalid_extracted_deal"
                validated_deal["correlation_id"] = str(uuid.uuid4())
            validated_deal = privacy.restore_pii(
                validated_deal,
                ctx.get("privacy_map", {}),
            )
            validated_deal.update({
                "context_id": ctx["context_id"],
                "chat_key": ctx["chat_key"],
                "chat_name": ctx["chat_name"],
                "chat_type": ctx["chat_type"],
                "message_ids": ctx["message_ids"],
                "group_name": ctx.get("group_name", "Default"),
                "message_indices": ctx["message_indices"],
                "message_number_map": ctx["message_number_map"],
                "snippet_text": ctx["snippet_text"],
                "evidence_message_ids": [
                    ctx["message_number_map"][citation]
                    for citation in {
                        citation
                        for citations in (
                            validated_deal.get("evidence")
                            if isinstance(validated_deal.get("evidence"), dict)
                            else {}
                        ).values()
                        if isinstance(citations, list)
                        for citation in citations
                        if isinstance(citation, str)
                    }
                    if citation in ctx["message_number_map"]
                ],
                "stack_id": ctx.get("stack_id"),
                "source_context_id": ctx["context_id"],
                "source_stack_id": ctx.get("stack_id"),
                "source_timestamp": (
                    context_datetime.isoformat() if context_datetime is not None else None
                ),
                "stack_status_hint": ctx.get("stack_status_hint"),
                "stack_events": ctx.get("stack_events", []),
                "call_tokens": tokens,
                "prompt_version": extraction_result["prompt_version"],
                "prompt_examples_lean": extraction_result.get(
                    "prompt_examples_lean",
                    config.PROMPT_EXAMPLES_LEAN,
                ),
                "model_name": pipeline.MODEL_NAME,
            })
            identification_results.append(match_result)
            extractions.append(validated_deal)

        if len(extractions) > 1:
            extractions, identification_results = pipeline.consolidate_deals_with_identifications(
                extractions,
                identification_results,
            )

        return {
            "extractions": extractions,
            "identification_results": identification_results,
            "tokens": tokens,
            "failed": False,
        }
    except Exception as error:
        error_category = (
            error.error_category
            if isinstance(error, _ContextExtractionFailure)
            else "context_processing_failed"
        )
        correlation_id = (
            error.correlation_id
            if isinstance(error, _ContextExtractionFailure)
            else str(uuid.uuid4())
        )
        logger.warning(
            "Context extraction failed: category=%s correlation_id=%s",
            error_category,
            correlation_id,
        )
        context_error = {
            "context_id": ctx["context_id"],
            "error": "Extraction failed for this context.",
            "error_category": error_category,
            "correlation_id": correlation_id,
            "raw_llm_output": None,
            "call_tokens": tokens,
            "chat_key": ctx["chat_key"],
            "chat_name": ctx["chat_name"],
            "chat_type": ctx["chat_type"],
            "message_ids": ctx["message_ids"],
        }
        failed_extraction = {
            "extraction_failed": True,
            **context_error,
            "message_indices": ctx["message_indices"],
            "message_number_map": ctx["message_number_map"],
            "prompt_version": pipeline.get_prompt_version(),
            "prompt_examples_lean": config.PROMPT_EXAMPLES_LEAN,
            "model_name": pipeline.MODEL_NAME,
        }
        return {
            "extractions": extractions + [failed_extraction],
            "identification_results": identification_results + [None],
            "tokens": tokens,
            "failed": True,
            "context_error": context_error,
        }


async def _run_extraction_job(
    upload_id: str,
    session: Dict[str, Any],
    job: Dict[str, Any],
    contexts: List[Dict[str, Any]],
    selected_contexts: List[Dict[str, Any]],
    skipped_low_relevance: List[Dict[str, Any]],
    skipped_context_limit: int,
) -> None:
    parsed_messages = session["parsed_messages"]
    context_results: List[Optional[Dict[str, Any]]] = [
        None for _ in selected_contexts
    ]
    next_context = 0
    semaphore = asyncio.Semaphore(config.LLM_CONCURRENCY)
    try:
        context_message_maps = {
            ctx["context_id"]: ctx["message_number_map"]
            for ctx in selected_contexts
        }
        reference_index = None
        government_reference_index = None
        reference_error = None
        if selected_contexts:
            try:
                reference_index = await run_in_threadpool(
                    get_bond_reference_index
                )
            except BondReferenceError:
                logger.error(
                    "Bond reference data is unavailable; check BOND_REFERENCE_CSV."
                )
                reference_error = (
                    "Bond reference data is unavailable. Check BOND_REFERENCE_CSV."
                )
            if config.GOVT_SECURITIES_CSV is not None:
                try:
                    government_reference_index = await run_in_threadpool(
                        get_government_securities_reference_index
                    )
                except BondReferenceError:
                    logger.error(
                        "Government securities reference data is unavailable; "
                        "check GOVT_SECURITIES_CSV."
                    )

        async def worker() -> None:
            nonlocal next_context
            while True:
                async with semaphore:
                    if job["cancel_requested"] or next_context >= len(selected_contexts):
                        return
                    context_index = next_context
                    next_context += 1
                    result = await _process_extraction_context(
                        selected_contexts[context_index],
                        parsed_messages,
                        reference_index,
                        reference_error,
                        government_reference_index,
                    )
                context_results[context_index] = result
                job["contexts_done"] += 1
                if result["failed"]:
                    job["contexts_failed"] += 1
                    job["context_errors"].append(result["context_error"])

        worker_count = min(config.LLM_CONCURRENCY, len(selected_contexts))
        if worker_count:
            await asyncio.gather(*(worker() for _ in range(worker_count)))

        cancelled_unstarted = len(selected_contexts) - next_context
        if job["cancel_requested"]:
            job["skipped"] += cancelled_unstarted

        extractions = []
        identification_results: List[Optional[BondMatchResult]] = []
        context_errors = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_reasoning_tokens = 0
        max_single_call_tokens = 0
        processed_contexts = 0
        failed_contexts = 0
        llm_calls = 0
        for result in context_results:
            if result is None:
                continue
            llm_calls += 1
            tokens = result["tokens"]
            prompt_tk = tokens.get("prompt_tokens", 0)
            completion_tk = tokens.get("completion_tokens", 0)
            reasoning_tk = tokens.get("reasoning_tokens", 0)
            total_tk = tokens.get(
                "total_tokens",
                prompt_tk + completion_tk,
            )
            total_prompt_tokens += prompt_tk
            total_completion_tokens += completion_tk
            total_reasoning_tokens += reasoning_tk
            max_single_call_tokens = max(max_single_call_tokens, total_tk)
            extractions.extend(result["extractions"])
            identification_results.extend(result["identification_results"])
            if result["failed"]:
                failed_contexts += 1
                context_errors.append(result["context_error"])
            else:
                processed_contexts += 1

        max_context_length = await run_in_threadpool(
            pipeline.get_model_context_length
        )
        overall_total_tokens = total_prompt_tokens + total_completion_tokens
        context_used = (
            max_single_call_tokens
            if max_single_call_tokens > 0
            else overall_total_tokens
        )
        context_percentage = (
            round((context_used / max_context_length) * 100, 4)
            if max_context_length
            else 0.0
        )
        token_usage = {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": overall_total_tokens,
            "reasoning_tokens": total_reasoning_tokens,
        }
        llm_usage = {
            "calls": llm_calls,
            "skipped_no_signal": sum(
                context.get("skip_reason") == "no_trade_signal"
                for context in skipped_low_relevance
            ),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": overall_total_tokens,
        }
        context_window = {
            "used_tokens": context_used,
            "max_tokens": max_context_length,
            "percentage": context_percentage,
            "model_name": pipeline.MODEL_NAME,
        }
        if len(extractions) > 1:
            extractions, identification_results = pipeline.consolidate_deals_with_identifications(
                extractions,
                identification_results,
            )
            for idx, deal in enumerate(extractions):
                if isinstance(deal, dict) and deal.pop("_consolidated", False):
                    re_id = pipeline.identify_extracted_bond(
                        deal,
                        parsed_messages,
                        deal.get("message_number_map") or {},
                        reference_index,
                        reference_error,
                        government_reference_index,
                    )
                    identification_results[idx] = re_id
                    deal["identification"] = identification_summary(re_id)
                    review_reasons, summary_needs_review = pipeline.compute_deal_review_summary(
                        deal,
                        deal["identification"],
                    )
                    deal["review_reasons"] = review_reasons
                    deal["needs_review"] = bool(
                        summary_needs_review
                        or bool(deal.get("errors"))
                        or any(
                            w in (deal.get("warnings") or [])
                            for w in (
                                "yield_out_of_expected_range",
                                "invalid_quantity_text",
                                "unparsed_maturity_text",
                                "settlement_needs_review",
                                "unlinked_cancellation_refusal",
                                "ambiguous_lifecycle_event",
                            )
                        )
                        or bool(deal.get("missing_fields"))
                        or bool(deal.get("settlement_needs_review"))
                    )

        for deal_index, deal in enumerate(extractions):
            if isinstance(deal, dict):
                deal.pop("_consolidated", None)
            deal["deal_index"] = deal_index
        deals_by_status = dict(sorted(Counter(
            deal.get("status") or "UNKNOWN"
            for deal in extractions
            if not deal.get("extraction_failed")
        ).items()))
        identification_by_status = dict(sorted(Counter(
            deal["identification"]["status"]
            for deal in extractions
            if not deal.get("extraction_failed")
            and isinstance(deal.get("identification"), dict)
            and deal["identification"].get("status")
        ).items()))
        parse_report = session.get("parse_report", {})
        system_count = sum(
            bool(message.get("is_system"))
            for message in parsed_messages
        )

        session["extractions"] = extractions
        session["identification_results"] = identification_results
        session["token_usage"] = token_usage
        session["context_window"] = context_window
        session["context_message_maps"] = context_message_maps
        session["prompt_version"] = pipeline.get_prompt_version()
        session["model_name"] = pipeline.MODEL_NAME
        session["context_errors"] = context_errors
        session["review_state"] = {}
        session["context_chat_info"] = {
            ctx["context_id"]: {
                "chat_key": ctx["chat_key"],
                "chat_name": ctx["chat_name"],
                "chat_type": ctx["chat_type"],
                "message_ids": ctx["message_ids"],
            }
            for ctx in selected_contexts
        }
        job["result"] = {
            "upload_id": upload_id,
            "trade_contexts_count": len(selected_contexts),
            "contexts_detected": len(contexts),
            "total_contexts_detected": len(contexts),
            "skipped_low_relevance": len(skipped_low_relevance),
            "skipped_context_limit": skipped_context_limit,
            "messages_parsed": len(parsed_messages),
            "media": parse_report.get("media", 0),
            "system": system_count,
            "skipped_on_parse": parse_report.get("skipped", 0),
            "processed": processed_contexts,
            "failed": failed_contexts,
            "context_errors": context_errors,
            "deals_by_status": deals_by_status,
            "identification_by_status": identification_by_status,
            "bond_reference_error": reference_error,
            "needs_review_count": sum(
                bool(deal.get("needs_review"))
                for deal in extractions
                if not deal.get("extraction_failed")
            ),
            "extractions": extractions,
            "prompt_version": pipeline.get_prompt_version(),
            "prompt_examples_lean": config.PROMPT_EXAMPLES_LEAN,
            "token_usage": token_usage,
            "llm_usage": llm_usage,
            "context_window": context_window,
            "unassigned_messages": session.get("unassigned_messages", []),
        }
        job["state"] = (
            "cancelled" if job["cancel_requested"] else "done"
        )
    except Exception:
        logger.exception("Extraction job failed upload_id=%s", upload_id)
        job["state"] = "failed"
        job["error"] = "Extraction job failed unexpectedly."
    finally:
        job["elapsed_seconds"] = time.monotonic() - job["started_monotonic"]
        session.pop("_extraction_task", None)


@app.patch("/deals/{upload_id}/{deal_index}")
async def update_extracted_deal(
    upload_id: str,
    deal_index: int,
    edits: DealEditRequest,
):
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail=(
                "Upload session expired or was not found. "
                "Please upload the file again."
            ),
        )

    extractions = session.get("extractions", [])
    position = _deal_position(extractions, deal_index)
    if position is None:
        raise HTTPException(status_code=404, detail="Deal not found.")
    deal = extractions[position]
    if deal.get("extraction_failed"):
        raise HTTPException(
            status_code=409,
            detail="Failed extractions cannot be edited.",
        )
    snippet_text = deal.get("snippet_text")
    message_number_map = deal.get("message_number_map")
    if not isinstance(snippet_text, str) or not snippet_text.strip():
        raise HTTPException(
            status_code=409,
            detail="The stored deal is missing its source snippet.",
        )
    if not isinstance(message_number_map, dict) or not message_number_map:
        raise HTTPException(
            status_code=409,
            detail="The stored deal is missing its message number map.",
        )

    edited_fields = edits.model_dump(exclude_unset=True)
    updated_deal = dict(deal)
    updated_deal.update(edited_fields)
    for field, value in edited_fields.items():
        updated_deal[field] = value

    deal_input = {
        field: updated_deal[field]
        for field in pipeline.DealExtraction.model_fields
        if field in updated_deal
        and not (field == "evidence_message_ids" and updated_deal[field] is None)
    }
    parsed_messages = session.get("parsed_messages", [])
    message_ids = set(deal.get("message_ids", []))
    message_datetimes = [
        message["dt"]
        for message in parsed_messages
        if message.get("message_id") in message_ids
        and isinstance(message.get("dt"), datetime)
    ]
    validate_target = getattr(pipeline.validate_extraction, "side_effect", None)
    validate_fn = (
        validate_target if callable(validate_target) else pipeline.validate_extraction
    )
    validate_params = inspect.signature(validate_fn).parameters
    validate_kwargs: Dict[str, Any] = {
        "context_snippet": snippet_text,
        "message_datetime": max(message_datetimes, default=None),
    }
    if "stack_status_hint" in validate_params:
        validate_kwargs["stack_status_hint"] = deal.get("stack_status_hint")
    if "stack_events" in validate_params:
        validate_kwargs["stack_events"] = deal.get("stack_events")
    if "message_number_map" in validate_params:
        validate_kwargs["message_number_map"] = message_number_map
    normalized_deal = pipeline.validate_extraction(
        deal_input,
        **validate_kwargs,
    )
    if normalized_deal.get("extraction_failed"):
        raise HTTPException(
            status_code=422,
            detail="The edited deal could not be validated.",
        )
    for field in edited_fields:
        if field == "status":
            updated_deal["status"] = edited_fields["status"]
        elif field == "isin_text":
            raw_isin = edited_fields["isin_text"]
            if raw_isin is None or not str(raw_isin).strip():
                updated_deal["isin_text"] = None
                updated_deal["partial_isin_text"] = None
            elif normalized_deal.get("isin_text") is not None:
                updated_deal["isin_text"] = normalized_deal["isin_text"]
                updated_deal["partial_isin_text"] = None
            elif pipeline.is_valid_isin(str(raw_isin).strip()):
                updated_deal["isin_text"] = str(raw_isin).strip().upper()
                updated_deal["partial_isin_text"] = None
            else:
                updated_deal["isin_text"] = None
                updated_deal["partial_isin_text"] = (
                    normalized_deal.get("partial_isin_text")
                    or str(raw_isin).strip()
                )
        elif field == "ytm":
            raw_ytm = edited_fields["ytm"]
            if raw_ytm is None:
                updated_deal["ytm"] = None
            elif normalized_deal.get("ytm") is not None:
                updated_deal["ytm"] = normalized_deal["ytm"]
            elif isinstance(raw_ytm, (int, float)) and not isinstance(raw_ytm, bool):
                updated_deal["ytm"] = float(raw_ytm)
            else:
                parsed_yc = pipeline.normalize_yield_coupon(f"YTM {raw_ytm}")
                updated_deal["ytm"] = (
                    parsed_yc["yields"][0] if parsed_yc.get("yields") else raw_ytm
                )
        elif field == "quantity_text":
            raw_qty = edited_fields["quantity_text"]
            updated_deal["quantity_text"] = raw_qty
            if raw_qty is None or not str(raw_qty).strip():
                updated_deal["normalized_quantity"] = None
            else:
                updated_deal["normalized_quantity"] = (
                    normalized_deal.get("normalized_quantity")
                    or pipeline.normalize_quantity(str(raw_qty))
                )
        elif field == "maturity_text":
            raw_mat = edited_fields["maturity_text"]
            updated_deal["maturity_text"] = raw_mat
            if raw_mat is None or not str(raw_mat).strip():
                updated_deal["maturity_date"] = None
                updated_deal["maturity_ym"] = None
            else:
                mat = pipeline.normalize_maturity(str(raw_mat))
                mat_date = mat.get("maturity_date")
                mat_ym = mat.get("maturity_ym")
                if mat_date is None and mat_ym is None:
                    try:
                        parsed_iso = datetime.strptime(
                            str(raw_mat).strip(), "%Y-%m-%d"
                        ).date()
                        mat_date = parsed_iso.isoformat()
                        mat_ym = mat_date[:7]
                    except ValueError:
                        pass
                updated_deal["maturity_date"] = mat_date
                updated_deal["maturity_ym"] = mat_ym
        elif field == "settlement_text":
            raw_settle = edited_fields["settlement_text"]
            updated_deal["settlement_text"] = raw_settle
            if raw_settle is None or not str(raw_settle).strip():
                updated_deal["settlement_date"] = None
                updated_deal["settlement_label"] = None
                updated_deal["settlement_needs_review"] = False
            else:
                latest_dt = max(message_datetimes, default=None)
                if normalized_deal.get("settlement_label") is not None:
                    updated_deal["settlement_date"] = normalized_deal.get("settlement_date")
                    updated_deal["settlement_label"] = normalized_deal.get("settlement_label")
                    updated_deal["settlement_needs_review"] = normalized_deal.get(
                        "settlement_needs_review"
                    )
                elif latest_dt is not None:
                    resolved_settle = pipeline.resolve_settlement(
                        str(raw_settle),
                        latest_dt,
                        market_holidays=config.MARKET_HOLIDAYS,
                    )
                    updated_deal["settlement_date"] = resolved_settle["settlement_date"]
                    updated_deal["settlement_label"] = resolved_settle["label"]
                    updated_deal["settlement_needs_review"] = resolved_settle["needs_review"]
                else:
                    updated_deal["settlement_date"] = None
                    updated_deal["settlement_label"] = (
                        "T1" if "t+1" in str(raw_settle).casefold() or "t1" in str(raw_settle).casefold()
                        else ("T0" if "t+0" in str(raw_settle).casefold() or "t0" in str(raw_settle).casefold() else None)
                    )
                    updated_deal["settlement_needs_review"] = True
        else:
            updated_deal[field] = edited_fields[field]
    if isinstance(normalized_deal.get("evidence"), dict):
        updated_evidence = dict(updated_deal.get("evidence") or {})
        for field in edited_fields:
            if (
                field == "status"
                and normalized_deal.get("status") != edited_fields["status"]
            ):
                continue
            if field in normalized_deal["evidence"]:
                updated_evidence[field] = normalized_deal["evidence"][field]
        updated_deal["evidence"] = updated_evidence
    user_edited_fields = set(updated_deal.get("user_edited_fields") or [])
    user_edited_fields.update(edited_fields.keys())
    updated_deal["user_edited_fields"] = sorted(user_edited_fields)
    updated_deal["deal_index"] = deal_index

    reference_index = None
    reference_error = None
    try:
        reference_index = get_bond_reference_index()
    except BondReferenceError:
        logger.error(
            "Bond reference data is unavailable; check BOND_REFERENCE_CSV."
        )
        reference_error = (
            "Bond reference data is unavailable. Check BOND_REFERENCE_CSV."
        )
    government_reference_index = None
    if config.GOVT_SECURITIES_CSV is not None:
        try:
            government_reference_index = get_government_securities_reference_index()
        except BondReferenceError:
            logger.error(
                "Government securities reference data is unavailable; "
                "check GOVT_SECURITIES_CSV."
            )

    identification_results = session.get("identification_results", [])
    previous_match_result = (
        identification_results[position]
        if position < len(identification_results)
        else None
    )
    identity_fields = {
        "isin_text",
        "bond_identity_text",
        "issuer_text",
        "maturity_text",
        "coupon_rate",
    }
    if identity_fields.intersection(edited_fields):
        match_result = pipeline.identify_extracted_bond(
            updated_deal,
            parsed_messages,
            message_number_map,
            reference_index,
            reference_error,
            government_reference_index,
        )
        updated_deal["identification"] = identification_summary(match_result)
    else:
        match_result = previous_match_result
        if previous_match_result is not None:
            updated_deal["identification"] = identification_summary(
                previous_match_result
            )

    if position >= len(identification_results):
        raise HTTPException(
            status_code=409,
            detail="Identification result is unavailable for this deal.",
        )
    identification_results[position] = match_result
    if (
        identity_fields
        | {"owner_side", "maturity_text", "settlement_text", "quantity_text", "ytm"}
    ).intersection(edited_fields) or updated_deal.get("price") is None:
        review_reasons, summary_needs_review = pipeline.compute_deal_review_summary(
            updated_deal,
            updated_deal.get("identification"),
            preserve_needs_review=False,
        )
        updated_deal["review_reasons"] = review_reasons
        updated_deal["needs_review"] = bool(summary_needs_review)
    extractions[position] = updated_deal
    session["identification_results"] = identification_results
    review_state = session.setdefault("review_state", {})
    review_state[deal_index] = "reviewed"
    return updated_deal


@app.post("/deals/{upload_id}/{deal_index}/review")
async def set_deal_review_state(
    upload_id: str,
    deal_index: int,
    review: ReviewStateRequest,
):
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail=(
                "Upload session expired or was not found. "
                "Please upload the file again."
            ),
        )

    extractions = session.get("extractions", [])
    position = _deal_position(extractions, deal_index)
    if position is None:
        raise HTTPException(status_code=404, detail="Deal not found.")
    if extractions[position].get("extraction_failed"):
        raise HTTPException(
            status_code=409,
            detail="Failed extractions cannot be reviewed.",
        )

    review_state = session.setdefault("review_state", {})
    if review.state == "not_reviewed":
        review_state.pop(deal_index, None)
    else:
        review_state[deal_index] = review.state
    return {"deal_index": deal_index, "state": review.state}


@app.post("/store/{upload_id}")
async def store_extracted_data(
    upload_id: str,
    update_existing: bool = False,
    request: Optional[StoreRequest] = Body(default=None),
):
    """
    Persist only reviewed deals and their referenced messages atomically.
    """
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail=(
                "Upload session expired or was not found. "
                "Please upload the file again."
            ),
        )

    parsed_messages = session.get("parsed_messages", [])
    extractions = session.get("extractions", [])
    verified_indices = request.verified_indices if request is not None else None
    if not verified_indices:
        raise HTTPException(
            status_code=400,
            detail="At least one reviewed deal index is required.",
        )

    review_state = session.get("review_state", {})
    if len(set(verified_indices)) != len(verified_indices):
        raise HTTPException(
            status_code=422,
            detail="Deal indices must not be duplicated.",
        )
    selected_deals = []
    identification_results = []
    session_identification_results = session.get(
        "identification_results",
        [],
    )
    for index in verified_indices:
        position = _deal_position(extractions, index)
        if position is None:
            raise HTTPException(
                status_code=422,
                detail="A deal index is out of range.",
            )
        deal = extractions[position]
        if deal.get("extraction_failed"):
            raise HTTPException(
                status_code=409,
                detail="Failed extractions cannot be stored.",
            )
        if review_state.get(index) != "reviewed":
            continue
        if position >= len(session_identification_results):
            raise HTTPException(
                status_code=409,
                detail="Identification result is missing for a reviewed deal.",
            )
        match_result = session_identification_results[position]
        if not isinstance(match_result, BondMatchResult):
            raise HTTPException(
                status_code=409,
                detail="Identification result is unavailable for a reviewed deal.",
            )
        selected_deals.append(deal)
        identification_results.append(match_result)

    deals_skipped = len(extractions) - len(selected_deals)
    if not selected_deals:
        return {
            "success": True,
            "upload_id": upload_id,
            "already_stored": False,
            "messages_inserted": 0,
            "messages_already_present": 0,
            "transactions_inserted": 0,
            "transactions_updated": 0,
            "transactions_skipped": 0,
            "messages_stored": 0,
            "bonds_stored": 0,
            "transactions_stored": 0,
            "deals_stored": 0,
            "deals_skipped": deals_skipped,
            "identification_by_status": {},
            "identification_skipped": 0,
            "message": f"No reviewed deals were stored; {deals_skipped} deals skipped.",
        }

    referenced_message_ids = set()
    selected_context_message_maps = {}
    context_message_maps = session.get("context_message_maps", {})
    for deal in selected_deals:
        deal_referenced_ids = set()
        deal_message_ids = deal.get("message_ids")
        if isinstance(deal_message_ids, list):
            deal_referenced_ids.update(
                message_id
                for message_id in deal_message_ids
                if isinstance(message_id, str)
            )
        evidence_message_ids = deal.get("evidence_message_ids")
        if isinstance(evidence_message_ids, list):
            deal_referenced_ids.update(
                message_id
                for message_id in evidence_message_ids
                if isinstance(message_id, str)
            )
        context_id = deal.get("context_id")
        message_number_map = (
            context_message_maps.get(context_id)
            or deal.get("message_number_map")
            or {}
        )
        if isinstance(message_number_map, dict):
            cited_numbers = {
                citation.strip()
                for citations in (deal.get("evidence") or {}).values()
                if isinstance(citations, list)
                for citation in citations
                if isinstance(citation, str)
            } if isinstance(deal.get("evidence"), dict) else set()
            cited_ids = {
                message_number_map[number]
                for number in cited_numbers
                if message_number_map.get(number)
            }
            deal_referenced_ids.update(cited_ids)
            if not deal_referenced_ids:
                deal_referenced_ids.update(message_number_map.values())
            if context_id:
                selected_context_message_maps[context_id] = {
                    number: message_id
                    for number, message_id in message_number_map.items()
                    if message_id in deal_referenced_ids
                }
        referenced_message_ids.update(deal_referenced_ids)

    selected_messages = [
        message
        for message in parsed_messages
        if message.get("message_id") in referenced_message_ids
    ]

    try:
        counts = storage.persist_upload(
            chat_id=upload_id,
            parsed_messages=selected_messages,
            validated_deals=selected_deals,
            context_message_maps=selected_context_message_maps,
            prompt_version=session.get("prompt_version"),
            model_name=session.get("model_name"),
            source_hash=session.get("source_hash"),
            update_existing=update_existing,
            defer_bond_creation=True,
            identification_results=identification_results,
        )

        identification_counts: Dict[str, int] = counts.get(
            "identification_by_status",
            {},
        )

        messages_inserted = counts.get(
            "messages_inserted",
            counts.get("messages_stored", 0),
        )
        messages_already_present = counts.get("messages_already_present", 0)
        transactions_inserted = counts.get(
            "transactions_inserted",
            counts.get("transactions_stored", 0),
        )
        transactions_updated = counts.get("transactions_updated", 0)
        transactions_skipped = counts.get("transactions_skipped", 0)
        already_stored = counts.get("already_stored", False)
        transactions_stored = counts.get(
            "transactions_stored",
            transactions_inserted + transactions_updated,
        )
        deals_stored = 0 if already_stored else transactions_stored
        deals_skipped += transactions_skipped
        if already_stored:
            message = (
                "This file was already stored; no records were changed. "
                f"{messages_already_present} messages already present "
                f"and {deals_skipped} deals skipped."
            )
        else:
            message = (
                f"Stored successfully — {messages_inserted} messages "
                f"inserted, {messages_already_present} already present, "
                f"{deals_stored} deals stored, and {deals_skipped} deals skipped."
            )
        return {
            "success": True,
            "upload_id": upload_id,
            "already_stored": already_stored,
            "messages_inserted": messages_inserted,
            "messages_already_present": messages_already_present,
            "transactions_inserted": transactions_inserted,
            "transactions_updated": transactions_updated,
            "transactions_skipped": transactions_skipped,
            "messages_stored": counts.get("messages_stored", messages_inserted),
            "bonds_stored": counts.get("bonds_stored", 0),
            "transactions_stored": transactions_stored,
            "deals_stored": deals_stored,
            "deals_skipped": deals_skipped,
            "identification_by_status": identification_counts,
            "identification_skipped": counts.get("identification_skipped", 0),
            "message": message,
        }
    except Exception:
        logger.error("Database storage failed upload_id=%s", upload_id)
        raise HTTPException(
            status_code=500,
            detail="Database storage failed.",
        )


@app.get("/data")
def get_database_records():
    """Retrieve records from the configured database for the inspector."""
    try:
        return storage.fetch_database_data()
    except Exception:
        logger.error("Failed to fetch database data")
        raise HTTPException(
            status_code=500,
            detail="Failed to fetch database data.",
        )


@app.get("/health/db")
def database_health():
    return storage.health_db()


@app.get("/samples")
def get_sample_files():
    """List available sample files for quick 1-click testing in UI."""
    samples = []
    candidates = [
        {"name": "chat_single_deal.txt", "description": "Single deal (6.65% GS 2026, 5 Cr @ 6.465)"},
        {"name": "chat_multiple_deals.txt", "description": "Multiple deals (7.18% SDL 2028 & 6.79% GS 2027)"},
        {"name": "chat_real_world.json", "description": "Real-world multi-channel JSON (Oxyzo, NHAI, HUDCO, etc.)"},
        {"name": "chat_noise_and_deal.txt", "description": "Small talk + single deal (8.25% SDL 2029)"},
        {"name": "chat_ambiguous.txt", "description": "Unconfirmed deal (Neither said 'done')"},
        {"name": "chat_no_deal.txt", "description": "Pure chit-chat (No bond discussion)"},
    ]

    for c in candidates:
        sample_path = SAMPLE_DIR / c["name"]
        if sample_path.is_file():
            samples.append({
                "name": c["name"],
                "path": f"testFiles/{c['name']}",
                "description": c["description"],
                "size": sample_path.stat().st_size,
            })

    return {"samples": samples}


@app.post("/load-sample/{filename}")
def load_sample_file(filename: str):
    """Load a sample file directly by name without having to upload via file picker."""
    safe_name = os.path.basename(filename)
    found_path = SAMPLE_DIR / safe_name

    if not found_path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample file {safe_name} not found.")

    with open(found_path, "rb") as f:
        content_bytes = f.read()
    raw_text = _decode_uploaded_chat(content_bytes)

    upload_id = str(uuid.uuid4())
    source_hash = hashlib.sha256(content_bytes).hexdigest()
    parsed_messages, parse_report = pipeline.parse_raw_chat_content(
        raw_text,
        chat_id=source_hash,
        return_report=True,
    )

    _store_upload_session(upload_id, {
        "upload_id": upload_id,
        "filename": safe_name,
        "source_hash": source_hash,
        "raw_text": raw_text,
        "parsed_messages": parsed_messages,
        "parse_report": parse_report,
        "extractions": [],
        "token_usage": {},
        "context_window": {},
        "context_message_maps": {},
        "prompt_version": pipeline.get_prompt_version(),
        "model_name": pipeline.MODEL_NAME,
    })

    return {
        "upload_id": upload_id,
        "filename": safe_name,
        "parsed_count": len(parsed_messages),
        "parse_report": parse_report,
        "messages": [
            {
                "message_id": m["message_id"],
                "sender": m["sender"],
                "timestamp": m["timestamp"],
                "message_text": m["message_text"],
                "group_name": m.get("group_name", "Default"),
            }
            for m in parsed_messages
        ],
    }


# Mount static assets
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
