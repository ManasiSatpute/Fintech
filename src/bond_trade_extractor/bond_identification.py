"""Build evidence-grounded Phase 4 matching requests from extracted deals."""

import re
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .bond_matching import (
    BondFieldEvidence,
    BondMatchRequest,
    BondMatchResult,
    match_bond,
)
from .bond_reference import (
    BondReferenceIndex,
    GovernmentSecuritiesReferenceIndex,
    issuer_alias_variants,
)
from .isin_utils import (
    IsinCandidate,
    IsinEvidence,
    IsinExtractionResult,
    IsinStatus,
    extract_isin_from_message,
    normalize_isin_candidate,
)


_IDENTITY_FIELDS = (
    "isin_text",
    "partial_isin_text",
    "bond_identity_text",
    "issuer_text",
    "maturity_text",
    "coupon_rate",
)


def _source_references(
    deal: Mapping[str, Any],
    message_number_map: Mapping[str, str],
    field_name: str,
) -> List[Tuple[str, str]]:
    evidence = deal.get("evidence")
    citations = evidence.get(field_name) if isinstance(evidence, dict) else None
    if not isinstance(citations, list):
        return []
    result = []
    for citation in citations:
        message_id = message_number_map.get(citation) if isinstance(citation, str) else None
        if message_id:
            result.append((citation, message_id))
    return result


def _find_value_span(source_text: str, value: Any) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    exact_start = source_text.casefold().find(text.casefold())
    if exact_start >= 0:
        return exact_start, exact_start + len(text)

    expression = re.escape(text)
    expression = re.sub(r"\\\s+", r"\\s+", expression)
    match = re.search(expression, source_text, re.IGNORECASE)
    if match:
        return match.start(), match.end()

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = re.escape(str(value))
        match = re.search(rf"(?<![\d.]){number}(?:\s*%)?(?![\d.])", source_text)
        if match:
            return match.start(), match.end()
    return None


def _field_evidence(
    deal: Mapping[str, Any],
    messages_by_id: Mapping[str, Mapping[str, Any]],
    message_number_map: Mapping[str, str],
    field_name: str,
    value: Any,
) -> Optional[BondFieldEvidence]:
    if value is None:
        return None
    for citation, message_id in _source_references(
        deal, message_number_map, field_name
    ):
        message = messages_by_id.get(message_id)
        if message is None:
            continue
        source_text = message.get("message_text")
        if not isinstance(source_text, str):
            continue
        span = _find_value_span(source_text, value)
        if span is None and field_name == "issuer_text":
            for alias in issuer_alias_variants(str(value)):
                span = _find_value_span(source_text, alias)
                if span is not None:
                    break
        if span is None:
            continue
        return BondFieldEvidence(
            field_name={
                "issuer_text": "issuer",
                "maturity_text": "maturity_date",
            }.get(field_name, field_name),
            message_id=message_id,
            source_message_text=source_text,
            start=span[0],
            end=span[1],
        )
    return None


def _instrument_type_evidence(
    deal: Mapping[str, Any],
    messages_by_id: Mapping[str, Mapping[str, Any]],
    message_number_map: Mapping[str, str],
    instrument_type: str,
) -> Optional[BondFieldEvidence]:
    patterns = {
        "SDL": r"\b(?:SDL|STATE DEVELOPMENT LOAN)\b",
        "TBILL": r"\b(?:T[- ]?BILLS?|TREASURY BILL)\b",
        "GS": r"\b(?:GS|GOVERNMENT SECURITY|GOVT(?:\.|ERNMENT)? BOND)\b",
    }
    pattern = patterns.get(instrument_type)
    if pattern is None:
        return None
    for field_name in ("instrument_type", "bond_identity_text", "security_description"):
        for citation, message_id in _source_references(
            deal,
            message_number_map,
            field_name,
        ):
            message = messages_by_id.get(message_id)
            source_text = message.get("message_text") if message else None
            if not isinstance(source_text, str):
                continue
            match = re.search(pattern, source_text, re.IGNORECASE)
            if match:
                return BondFieldEvidence(
                    field_name="instrument_type",
                    message_id=message_id,
                    source_message_text=source_text,
                    start=match.start(),
                    end=match.end(),
                )
    return None


def _identity_term_evidence(
    deal: Mapping[str, Any],
    message_number_map: Mapping[str, str],
    messages_by_id: Mapping[str, Mapping[str, Any]],
    instrument_type: str,
) -> Tuple[
    Optional[str],
    Optional[BondFieldEvidence],
    Optional[str],
    Optional[BondFieldEvidence],
]:
    instrument_patterns = {
        "SDL": r"\b(?:SDL|STATE DEVELOPMENT LOAN)\b",
        "TBILL": r"\b(?:T[- ]?BILLS?|TREASURY BILL)\b",
        "GS": r"\b(?:GS|GOVERNMENT SECURITY|GOVT(?:\.|ERNMENT)? BOND)\b",
    }
    pattern = instrument_patterns.get(instrument_type)
    if pattern is None:
        return None, None, None, None
    for field_name in ("bond_identity_text", "instrument_type"):
        for citation, message_id in _source_references(
            deal,
            message_number_map,
            field_name,
        ):
            message = messages_by_id.get(message_id)
            source_text = message.get("message_text") if message else None
            if not isinstance(source_text, str):
                continue
            instrument = re.search(pattern, source_text, re.IGNORECASE)
            if instrument is None:
                continue
            before_text = source_text[:instrument.start()]
            after_text = source_text[instrument.end():]
            maturity = re.search(
                r"\b(20\d{2})\b",
                after_text,
            )
            coupon = re.search(
                r"(?<![\d.])(\d{1,2}\.\d{1,4})\s*%?\s*$",
                before_text,
            ) or re.search(
                r"(?<![\d.])(\d{1,2})\s*%\s*$",
                before_text,
            )
            coupon_offset = 0
            if coupon is None:
                after_limit = maturity.start() if maturity is not None else len(after_text)
                after_coupon_zone = after_text[:after_limit]
                coupon = re.search(
                    r"(?<![\d.])(\d{1,2}\.\d{1,4})\s*%?(?![\d.])",
                    after_coupon_zone,
                ) or re.search(
                    r"(?<![\d.])(\d{1,2})\s*%(?![\d.])",
                    after_coupon_zone,
                )
                if coupon is None and maturity is not None:
                    trailing_zone = after_text[maturity.end():]
                    trailing_coupon = re.search(
                        r"(?<![\d.@])(\d{1,2}(?:\.\d{1,4})?)\s*%(?![\d.])",
                        trailing_zone,
                    )
                    if trailing_coupon is not None and not re.search(
                        r"(?:@|ytm|yield|price)\s*$",
                        trailing_zone[:trailing_coupon.start()],
                        re.IGNORECASE,
                    ):
                        coupon = trailing_coupon
                        coupon_offset = instrument.end() + maturity.end()
                if coupon is not None and coupon_offset == 0:
                    coupon_offset = instrument.end()
            coupon_value = coupon.group(1) if coupon else None
            coupon_evidence = (
                BondFieldEvidence(
                    field_name="coupon_rate",
                    message_id=message_id,
                    source_message_text=source_text,
                    start=coupon_offset + coupon.start(1),
                    end=coupon_offset + coupon.end(1),
                )
                if coupon
                else None
            )
            maturity_value = maturity.group(1) if maturity else None
            maturity_evidence = (
                BondFieldEvidence(
                    field_name="maturity_date",
                    message_id=message_id,
                    source_message_text=source_text,
                    start=instrument.end() + maturity.start(1),
                    end=instrument.end() + maturity.end(1),
                )
                if maturity
                else None
            )
            return (
                coupon_value,
                coupon_evidence,
                maturity_value,
                maturity_evidence,
            )
    return None, None, None, None


def _isin_result(
    deal: Mapping[str, Any],
    parsed_messages: Sequence[Mapping[str, Any]],
    message_number_map: Mapping[str, str],
) -> Tuple[Optional[IsinExtractionResult], Optional[str]]:
    messages_by_id = {
        message.get("message_id"): message
        for message in parsed_messages
        if isinstance(message.get("message_id"), str)
    }
    references = []
    seen_messages = set()
    for field_name in _IDENTITY_FIELDS:
        for citation, message_id in _source_references(
            deal, message_number_map, field_name
        ):
            if message_id not in seen_messages and message_id in messages_by_id:
                seen_messages.add(message_id)
                references.append((citation, message_id))
    if not references:
        return None, None

    extracted = []
    for citation, message_id in references:
        source_text = messages_by_id[message_id].get("message_text", "")
        if not isinstance(source_text, str):
            continue
        result = extract_isin_from_message(source_text, message_id)
        for candidate in result.candidates:
            extracted.append((citation, message_id, candidate))
    if not extracted:
        return None, references[0][1]

    anchor_message_id = extracted[0][1]
    evidence_by_isin: Dict[str, List[IsinEvidence]] = {}
    candidate_by_isin: Dict[str, IsinCandidate] = {}
    for citation, message_id, candidate in extracted:
        candidate_by_isin.setdefault(candidate.normalized_identifier, candidate)
        for evidence in candidate.evidence:
            if message_id == anchor_message_id:
                linked_evidence = replace(
                    evidence,
                    relationship="direct_message",
                    linked_to_message_id=None,
                    link_evidence=None,
                )
            else:
                linked_evidence = replace(
                    evidence,
                    relationship="linked_message",
                    linked_to_message_id=anchor_message_id,
                    link_evidence=f"Deal identity evidence cited from {citation}.",
                )
            evidence_by_isin.setdefault(candidate.normalized_identifier, []).append(
                linked_evidence
            )

    candidates = tuple(
        replace(
            candidate_by_isin[normalized],
            evidence=tuple(evidence_by_isin[normalized]),
        )
        for normalized in evidence_by_isin
    )
    if len(candidates) > 1:
        status = IsinStatus.MULTIPLE_CANDIDATES
        selected = None
    else:
        selected = candidates[0]
        if not selected.format_valid:
            status = IsinStatus.INVALID_FORMAT
        elif not selected.checksum_valid:
            status = IsinStatus.CHECKSUM_FAILURE
        else:
            status = IsinStatus.VALID_ISIN
    source_evidence = tuple(
        evidence for candidate in candidates for evidence in candidate.evidence
    )
    result = IsinExtractionResult(
        status=status,
        original_identifier=(
            selected.original_identifier if selected is not None else None
        ),
        normalized_identifier=(
            selected.normalized_identifier if selected is not None else None
        ),
        candidates=candidates,
        source_evidence=source_evidence,
    )
    return result, anchor_message_id


def identify_extracted_deal(
    deal: Mapping[str, Any],
    parsed_messages: Sequence[Mapping[str, Any]],
    message_number_map: Mapping[str, str],
    reference_index: Optional[BondReferenceIndex],
    reference_error: Optional[str] = None,
    government_reference_index: Optional[GovernmentSecuritiesReferenceIndex] = None,
) -> BondMatchResult:
    """Match only source values connected to this deal by its field citations."""
    messages_by_id = {
        message.get("message_id"): message
        for message in parsed_messages
        if isinstance(message.get("message_id"), str)
    }
    isin_result, identifier_message_id = _isin_result(
        deal, parsed_messages, message_number_map
    )
    issuer_evidence = _field_evidence(
        deal,
        messages_by_id,
        message_number_map,
        "issuer_text",
        deal.get("issuer_text"),
    )
    maturity_evidence = _field_evidence(
        deal,
        messages_by_id,
        message_number_map,
        "maturity_text",
        deal.get("maturity_text"),
    )
    coupon_evidence = _field_evidence(
        deal,
        messages_by_id,
        message_number_map,
        "coupon_rate",
        deal.get("coupon_rate"),
    )
    identity_text = " ".join(
        str(deal.get(field) or "")
        for field in ("instrument_type", "bond_identity_text", "security_description")
    )
    instrument_type = str(deal.get("instrument_type") or "").upper()
    if not instrument_type:
        if re.search(r"\b(?:SDL|STATE DEVELOPMENT LOAN)\b", identity_text, re.I):
            instrument_type = "SDL"
        elif re.search(r"\b(?:T[- ]?BILLS?|TREASURY BILL)\b", identity_text, re.I):
            instrument_type = "TBILL"
        elif re.search(
            r"\b(?:GS|GOVERNMENT SECURITY|GOVT(?:\.|ERNMENT)? BOND)\b",
            identity_text,
            re.I,
        ):
            instrument_type = "GS"
    instrument_type_evidence = (
        _instrument_type_evidence(
            deal,
            messages_by_id,
            message_number_map,
            instrument_type,
        )
        if instrument_type
        else None
    )
    derived_coupon, derived_coupon_evidence, derived_maturity, derived_maturity_evidence = (
        _identity_term_evidence(
            deal,
            message_number_map,
            messages_by_id,
            instrument_type,
        )
        if instrument_type
        else (None, None, None, None)
    )
    if deal.get("coupon_rate") is None and derived_coupon is not None:
        coupon_rate = derived_coupon
        coupon_evidence = derived_coupon_evidence
    else:
        coupon_rate = deal.get("coupon_rate")
    if deal.get("maturity_text") is None and derived_maturity is not None:
        maturity_text = derived_maturity
        maturity_evidence = derived_maturity_evidence
    else:
        maturity_text = deal.get("maturity_text")
    anchor_message_id = (
        identifier_message_id
        or (issuer_evidence.message_id if issuer_evidence else None)
        or (maturity_evidence.message_id if maturity_evidence else None)
        or (coupon_evidence.message_id if coupon_evidence else None)
        or (
            instrument_type_evidence.message_id
            if instrument_type_evidence
            else None
        )
        or ""
    )
    linked_evidence = []
    for evidence in (issuer_evidence, maturity_evidence, coupon_evidence):
        if evidence is None:
            linked_evidence.append(None)
        elif evidence.message_id == anchor_message_id:
            linked_evidence.append(evidence)
        else:
            linked_evidence.append(
                replace(
                    evidence,
                    linked_to_message_id=anchor_message_id,
                    link_evidence=(
                        "The field is cited as evidence for the same extracted deal."
                    ),
                )
            )
    linked_instrument_evidence = instrument_type_evidence
    if (
        instrument_type_evidence is not None
        and instrument_type_evidence.message_id != anchor_message_id
    ):
        linked_instrument_evidence = replace(
            instrument_type_evidence,
            linked_to_message_id=anchor_message_id,
            link_evidence="The instrument is cited for this extracted deal.",
        )

    reviewer_fields = set(deal.get("user_edited_fields") or [])
    reviewer_secondary_map = {
        "issuer_text": "issuer",
        "maturity_text": "maturity_date",
        "coupon_rate": "coupon_rate",
    }
    reviewer_edited_secondary = tuple(
        mapped
        for raw, mapped in reviewer_secondary_map.items()
        if raw in reviewer_fields
        and deal.get(raw) is not None
        and (not isinstance(deal.get(raw), str) or bool(str(deal.get(raw)).strip()))
    )
    if not anchor_message_id and reviewer_edited_secondary:
        raw_message_ids = deal.get("message_ids") or []
        if raw_message_ids and isinstance(raw_message_ids[0], str):
            anchor_message_id = raw_message_ids[0]
    reviewer_isin = deal.get("isin_text")
    reviewer_selected_isin = (
        "isin_text" in reviewer_fields
        and isinstance(reviewer_isin, str)
        and bool(reviewer_isin.strip())
    )
    result = match_bond(
        BondMatchRequest(
            trade_message_id=anchor_message_id,
            isin_result=isin_result,
            raw_issuer_text=deal.get("issuer_text"),
            issuer_evidence=linked_evidence[0],
            maturity_date=maturity_text,
            maturity_evidence=linked_evidence[1],
            coupon_rate=coupon_rate,
            coupon_evidence=linked_evidence[2],
            instrument_type=instrument_type or None,
            instrument_type_evidence=linked_instrument_evidence,
            reviewer_isin=reviewer_isin,
            reviewer_selected_isin=reviewer_selected_isin,
            reviewer_edited_fields=reviewer_edited_secondary,
        ),
        reference_index,
        government_reference_index,
    )
    if reference_error:
        result = replace(
            result,
            explanation=(
                "Bond reference data is unavailable. Check BOND_REFERENCE_CSV "
                "before using this identification result."
            ),
        )
    return result


def identification_summary(result: BondMatchResult) -> Dict[str, Any]:
    return {
        "status": result.status.value,
        "matching_method": result.matching_method,
        "explanation": result.explanation,
        "normalized_isin": result.normalized_isin,
        "raw_issuer_text": result.raw_issuer_text,
        "normalized_issuer_key": result.normalized_issuer_key,
        "matched_isin": (
            result.matched_reference.normalized_isin
            if result.matched_reference is not None
            else None
        ),
        "candidate_isins": [
            record.normalized_isin for record in result.candidate_references
        ],
        "instrument_type": result.instrument_type,
        "coupon_rate": (
            float(result.coupon_rate)
            if result.coupon_rate is not None
            else None
        ),
        "maturity_year": result.maturity_year,
        "reviewer_selected_isin": result.reviewer_selected_isin,
    }
