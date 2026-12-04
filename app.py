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
import logging
import os
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictInt
from starlette.concurrency import run_in_threadpool

import config
import db
import llm_client
import pipeline
import privacy
from bond_matching import BondMatchResult
from bond_reference import BondReferenceError, get_bond_reference_index
from bond_identification import identification_summary

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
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
    status: Optional[
        Literal[
            "INITIATED",
            "NEGOTIATING",
            "CONCLUDED",
            "CANCELLED",
            "UNCERTAIN",
            "DISCARDED",
        ]
    ] = None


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


def _prune_expired_upload_sessions(now: float) -> None:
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
    _prune_expired_upload_sessions(now)
    session["_created_monotonic"] = now
    UPLOAD_SESSIONS[upload_id] = session


def _get_upload_session(upload_id: str) -> Optional[Dict[str, Any]]:
    now = time.monotonic()
    _prune_expired_upload_sessions(now)
    return UPLOAD_SESSIONS.get(upload_id)


# Ensure static folder exists
os.makedirs("static", exist_ok=True)
db.init_db()


@app.get("/")
def get_index():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Step 1 & 2: Receive WhatsApp .txt or .json export, parse raw messages,
    return parsed messages immediately to frontend (Step 3).
    """
    try:
        content_bytes = await file.read()
        raw_text = content_bytes.decode("utf-8", errors="replace")
    except Exception:
        logger.exception("Failed to read uploaded file")
        raise HTTPException(status_code=400, detail="Failed to read uploaded file.")

    upload_id = str(uuid.uuid4())
    filename = file.filename or "chat_export.txt"

    parsed_messages, parse_report = pipeline.parse_raw_chat_content(
        raw_text,
        chat_id=upload_id,
        return_report=True,
    )

    _store_upload_session(upload_id, {
        "upload_id": upload_id,
        "filename": filename,
        "source_hash": hashlib.sha256(content_bytes).hexdigest(),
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
        raise HTTPException(status_code=404, detail="Upload session not found. Please upload a file first.")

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

    parsed_messages = session["parsed_messages"]
    contexts, skipped_low_relevance = pipeline.group_into_trade_contexts(
        parsed_messages,
        return_skipped=True,
    )
    contexts.sort(key=lambda context: context["start"])

    selected_contexts = contexts
    if config.MAX_CONTEXTS is not None:
        selected_contexts = selected_contexts[:config.MAX_CONTEXTS]
    skipped_context_limit = len(contexts) - len(selected_contexts)

    job = {
        "job_id": str(uuid.uuid4()),
        "state": "running",
        "contexts_total": len(selected_contexts),
        "contexts_done": 0,
        "contexts_failed": 0,
        "skipped": len(skipped_low_relevance) + skipped_context_limit,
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
            skipped_context_limit,
        )
    )
    return {
        "job_id": job["job_id"],
        "contexts_total": job["contexts_total"],
    }


@app.get("/extract/{upload_id}/progress")
async def extraction_progress(upload_id: str):
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(status_code=404, detail="Upload session not found.")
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
        raise HTTPException(status_code=404, detail="Upload session not found.")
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


async def _process_extraction_context(
    ctx: Dict[str, Any],
    parsed_messages: List[Dict[str, Any]],
    reference_index: Any,
    reference_error: Optional[str],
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
            validated_deal = pipeline.validate_extraction(
                deal,
                context_snippet=ctx["snippet_text"],
                message_datetime=context_datetime,
            )
            if validated_deal.get("extraction_failed"):
                validated_deal.pop("raw_text", None)
                validated_deal["error"] = (
                    "A model deal could not be validated."
                )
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
                "call_tokens": tokens,
                "prompt_version": extraction_result["prompt_version"],
                "prompt_examples_lean": extraction_result.get(
                    "prompt_examples_lean",
                    config.PROMPT_EXAMPLES_LEAN,
                ),
                "model_name": pipeline.MODEL_NAME,
            })
            match_result = pipeline.identify_extracted_bond(
                validated_deal,
                parsed_messages,
                ctx["message_number_map"],
                reference_index,
                reference_error,
            )
            validated_deal["identification"] = identification_summary(
                match_result
            )
            identification_results.append(match_result)
            extractions.append(validated_deal)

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
        for deal_index, deal in enumerate(extractions):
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
        raise HTTPException(status_code=404, detail="Upload session not found.")

    extractions = session.get("extractions", [])
    if deal_index < 0 or deal_index >= len(extractions):
        raise HTTPException(status_code=404, detail="Deal not found.")
    deal = extractions[deal_index]
    if deal.get("extraction_failed"):
        raise HTTPException(
            status_code=409,
            detail="Failed extractions cannot be edited.",
        )

    deal_input = {
        field: deal.get(field)
        for field in pipeline.DealExtraction.model_fields
    }
    deal_input.update(edits.model_dump(exclude_unset=True))
    parsed_messages = session.get("parsed_messages", [])
    message_ids = set(deal.get("message_ids", []))
    message_datetimes = [
        message["dt"]
        for message in parsed_messages
        if message.get("message_id") in message_ids
        and isinstance(message.get("dt"), datetime)
    ]
    normalized_deal = pipeline.validate_extraction(
        deal_input,
        context_snippet=deal.get("snippet_text"),
        message_datetime=max(message_datetimes, default=None),
    )
    if normalized_deal.get("extraction_failed"):
        raise HTTPException(
            status_code=422,
            detail="The edited deal could not be validated.",
        )
    updated_deal = {**deal, **normalized_deal}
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

    match_result = pipeline.identify_extracted_bond(
        updated_deal,
        parsed_messages,
        deal.get("message_number_map", {}),
        reference_index,
        reference_error,
    )
    updated_deal["identification"] = identification_summary(match_result)

    identification_results = session.get("identification_results", [])
    if deal_index >= len(identification_results):
        raise HTTPException(
            status_code=409,
            detail="Identification result is unavailable for this deal.",
        )
    identification_results[deal_index] = match_result
    extractions[deal_index] = updated_deal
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
        raise HTTPException(status_code=404, detail="Upload session not found.")

    extractions = session.get("extractions", [])
    if deal_index < 0 or deal_index >= len(extractions):
        raise HTTPException(status_code=404, detail="Deal not found.")
    if extractions[deal_index].get("extraction_failed"):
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
    Step 8 & 9: Persist parsed messages, distinct bonds, and transactions
    into SQLite database in a single atomic transaction.
    """
    session = _get_upload_session(upload_id)
    if not session:
        raise HTTPException(status_code=404, detail="Upload session not found.")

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
        if index < 0 or index >= len(extractions):
            raise HTTPException(
                status_code=422,
                detail="A deal index is out of range.",
            )
        deal = extractions[index]
        if deal.get("extraction_failed"):
            raise HTTPException(
                status_code=409,
                detail="Failed extractions cannot be stored.",
            )
        if review_state.get(index) != "reviewed":
            raise HTTPException(
                status_code=409,
                detail="Every stored deal must be reviewed.",
            )
        if index >= len(session_identification_results):
            raise HTTPException(
                status_code=409,
                detail="Identification result is missing for a reviewed deal.",
            )
        match_result = session_identification_results[index]
        if not isinstance(match_result, BondMatchResult):
            raise HTTPException(
                status_code=409,
                detail="Identification result is unavailable for a reviewed deal.",
            )
        selected_deals.append(deal)
        identification_results.append(match_result)

    try:
        counts = db.persist_upload(
            db_path=db.DB_PATH,
            chat_id=upload_id,
            parsed_messages=parsed_messages,
            validated_deals=selected_deals,
            context_message_maps=session.get("context_message_maps", {}),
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
        if already_stored:
            message = (
                "This file was already stored; no records were changed. "
                f"{messages_already_present} messages already present "
                f"and {transactions_skipped} transactions skipped."
            )
        else:
            message = (
                f"Stored successfully — {messages_inserted} messages "
                f"inserted, {messages_already_present} already present, "
                f"{transactions_inserted} transactions inserted, "
                f"{transactions_updated} updated, and "
                f"{transactions_skipped} skipped."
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
            "transactions_stored": counts.get(
                "transactions_stored",
                transactions_inserted + transactions_updated,
            ),
            "identification_by_status": identification_counts,
            "identification_skipped": counts.get("identification_skipped", 0),
            "message": message,
        }
    except Exception:
        logger.exception("Database storage failed")
        raise HTTPException(
            status_code=500,
            detail="Database storage failed.",
        )


@app.get("/data")
def get_database_records():
    """Retrieve all current records in SQLite for interactive database inspector."""
    try:
        return db.fetch_database_data(db.DB_PATH)
    except Exception:
        logger.exception("Failed to fetch database data")
        raise HTTPException(
            status_code=500,
            detail="Failed to fetch database data.",
        )


@app.get("/samples")
def get_sample_files():
    """List available sample files for quick 1-click testing in UI."""
    samples = []
    candidates = [
        {"name": "chat_single_deal.txt", "path": "testFiles/chat_single_deal.txt", "description": "Single deal (6.65% GS 2026, 5 Cr @ 6.465)"},
        {"name": "chat_multiple_deals.txt", "path": "testFiles/chat_multiple_deals.txt", "description": "Multiple deals (7.18% SDL 2028 & 6.79% GS 2027)"},
        {"name": "chat_real_world.json", "path": "testFiles/chat_real_world.json", "description": "Real-world multi-channel JSON (Oxyzo, NHAI, HUDCO, etc.)"},
        {"name": "chat_noise_and_deal.txt", "path": "testFiles/chat_noise_and_deal.txt", "description": "Small talk + single deal (8.25% SDL 2029)"},
        {"name": "chat_ambiguous.txt", "path": "testFiles/chat_ambiguous.txt", "description": "Unconfirmed deal (Neither said 'done')"},
        {"name": "chat_no_deal.txt", "path": "testFiles/chat_no_deal.txt", "description": "Pure chit-chat (No bond discussion)"},
        {"name": "chat_2.txt", "path": "chat_2.txt", "description": "Original chat_2.txt (6.65% GS 2026)"},
    ]

    for c in candidates:
        if os.path.exists(c["path"]):
            samples.append({
                "name": c["name"],
                "path": c["path"],
                "description": c["description"],
                "size": os.path.getsize(c["path"]),
            })

    return {"samples": samples}


@app.post("/load-sample/{filename}")
def load_sample_file(filename: str):
    """Load a sample file directly by name without having to upload via file picker."""
    safe_name = os.path.basename(filename)
    candidates = [f"testFiles/{safe_name}", safe_name]
    found_path = None
    for p in candidates:
        if os.path.exists(p):
            found_path = p
            break

    if not found_path:
        raise HTTPException(status_code=404, detail=f"Sample file {safe_name} not found.")

    with open(found_path, "rb") as f:
        content_bytes = f.read()
    raw_text = content_bytes.decode("utf-8", errors="replace")

    upload_id = str(uuid.uuid4())
    parsed_messages, parse_report = pipeline.parse_raw_chat_content(
        raw_text,
        chat_id=upload_id,
        return_report=True,
    )

    _store_upload_session(upload_id, {
        "upload_id": upload_id,
        "filename": safe_name,
        "source_hash": hashlib.sha256(content_bytes).hexdigest(),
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
app.mount("/static", StaticFiles(directory="static"), name="static")
