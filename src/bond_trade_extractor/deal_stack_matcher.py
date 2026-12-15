"""
Deterministic Message-to-Stack Matcher for Dynamic WhatsApp Bond Trade Deal Stacking.

Implements the 8-tier evidence hierarchy:
1. Explicit WhatsApp reply-to relationship (decisive)
2. Exact ISIN match (with hard conflict detection on differing ISINs)
3. Instrument and issuer identity (with conflict detection on different instruments/issuers)
4. Maturity, coupon, rating, and tenor similarity (with conflict detection on different maturities/coupons)
5. Buyer/seller or counterparty continuity
6. Transaction intent and negotiation continuity
7. Quantity, price, and yield continuity
8. Time proximity as supporting evidence only

Produces explainable scoring, detects hard bond conflicts, and handles ambiguity
with configurable thresholds from config.py.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import config
from .bond_reference import load_issuer_aliases, parse_reference_maturity_date
from .deal_stack_models import (
    AssignmentDecision,
    CandidateMatchScore,
    DealStack,
    DealTerms,
    EvidenceTier,
    MessageBondFeatures,
    StackAssignmentResult,
    StackState,
    StackStatus,
)
from .isin_utils import extract_isin_from_message
from .lifecycle import classify_message_lifecycle_event, is_bare_acknowledgement
from .normalize import (
    is_valid_isin,
    normalize_maturity,
    normalize_quantity,
    normalize_yield_coupon,
    resolve_settlement,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 1. COMPILED REGEX PATTERNS FOR FEATURE EXTRACTION
# --------------------------------------------------------------------------

_LEXICON_PATH = Path(__file__).with_name("lexicon.json")
with _LEXICON_PATH.open(encoding="utf-8") as _lexicon_file:
    _LEXICON_DATA = json.load(_lexicon_file)
if not isinstance(_LEXICON_DATA, dict) or any(
    not isinstance(category, str)
    or not isinstance(entries, list)
    or not all(isinstance(entry, str) and entry.strip() for entry in entries)
    for category, entries in _LEXICON_DATA.items()
):
    raise ValueError(f"Invalid lexicon configuration: {_LEXICON_PATH}")


def _configured_categories(prefix: str) -> Dict[str, Tuple[str, ...]]:
    marker = f"{prefix}:"
    return {
        category[len(marker):]: tuple(entries)
        for category, entries in _LEXICON_DATA.items()
        if category.startswith(marker) and category[len(marker):].strip()
    }


_ISSUER_CONFIG = load_issuer_aliases()
_INSTRUMENT_ALIASES = _configured_categories("instrument")
_INSTRUMENT_INDUSTRIES = _configured_categories("instrument_industry")
_INDUSTRY_ALIASES = _configured_categories("industry")
if not _INSTRUMENT_ALIASES or not _INDUSTRY_ALIASES:
    raise ValueError(f"Missing instrument or industry data in {_LEXICON_PATH}")

_CHITCHAT_PATTERNS = [
    re.compile(r"^\s*(?:hi|hello|hey|gm|gn|good\s+(?:morning|afternoon|evening|night))\s*[!.]*\s*$", re.I),
    re.compile(r"^\s*(?:thanks|thank\s+you|thx|ty|welcome|you['\s]?re\s+welcome)\s*[!.]*\s*$", re.I),
    re.compile(r"^\s*(?:bye|goodbye|cya|take\s+care|tc|have\s+a\s+good\s+day)\s*[!.]*\s*$", re.I),
    re.compile(r"^\s*(?:how\s+are\s+you|kaisa\s+hai|sab\s+theek|all\s+good)\s*[?!.]*\s*$", re.I),
    re.compile(r"^\s*(?:happy\s+(?:diwali|new\s+year|holi|weekend))\s*[!.]*\s*$", re.I),
]

_INSTRUMENT_PATTERNS = [
    (
        re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.I),
        canonical,
    )
    for canonical, aliases in _INSTRUMENT_ALIASES.items()
    for alias in sorted(aliases, key=len, reverse=True)
]
_ISSUER_REGEXES = sorted(
    (
        (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.I), issuer)
        for issuer, entry in _ISSUER_CONFIG.items()
        for alias in entry.aliases
    ),
    key=lambda item: len(item[0].pattern),
    reverse=True,
)
_ISSUER_INDUSTRY_MAP = {
    issuer: entry.industry
    for issuer, entry in _ISSUER_CONFIG.items()
    if entry.industry
}
_EXPLICIT_INDUSTRY_PATTERNS = [
    (
        re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.I),
        industry,
    )
    for industry, aliases in _INDUSTRY_ALIASES.items()
    for alias in sorted(aliases, key=len, reverse=True)
]
_INSTRUMENT_ALIAS_PATTERN = "|".join(
    re.escape(alias)
    for aliases in _INSTRUMENT_ALIASES.values()
    for alias in sorted(aliases, key=len, reverse=True)
)

_MATURITY_DATE_RE = re.compile(
    r"(?<!\d)(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
    r"\d{1,2}[-/.][A-Za-z]{3}[-/.]\d{2,4}|"
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})(?!\d)"
)
_MATURITY_YEAR_RE = re.compile(
    r"\b(?:(?:maturing|maturity|tenor|due)?\s*(?:in|on)?\s*)?"
    r"(?P<year>20[2-5][0-9])\b",
    re.I,
)

_COUPON_IN_NAME_RE = re.compile(
    r"\b(?P<rate>\d{1,2}(?:\.\d{1,4})?)\s*%\s*(?P<name>[A-Za-z0-9\-]+)",
    re.I,
)
_COUPON_LABELED_RE = re.compile(
    r"\bcoupon(?:\s+rate)?\s*(?:is|:|=)?\s*(?P<rate>\d{1,2}(?:\.\d{1,4})?)\s*%?",
    re.I,
)
_EXPLICIT_BUYER_RE = re.compile(
    r"\bbuyer\s*(?:is|:|=)\s*(?P<name>[A-Za-z0-9][A-Za-z0-9 ._-]{0,40}?)(?=[,.;!\n]|$)",
    re.I,
)
_EXPLICIT_SELLER_RE = re.compile(
    r"\bseller\s*(?:is|:|=)\s*(?P<name>[A-Za-z0-9][A-Za-z0-9 ._-]{0,40}?)(?=[,.;!\n]|$)",
    re.I,
)
_SETTLEMENT_SEGMENT_RE = re.compile(
    r"\b(?:settlement|settle|val(?:ue)?\s+date|t\s*\+\s*[012])\b[^;\n]*",
    re.I,
)
_POST_SEAL_FOLLOWUP_RE = re.compile(
    r"\b(?:confirming|confirmed|buyer\s*(?:is|:)|seller\s*(?:is|:)|maturity|settlement|"
    r"credit\s+rating|owner\s+side|initiate(?:\s+the)?\s+deal|deal\s+initiated|"
    r"isin|identification|will\s+update|please\s+update|once\s+identified)\b",
    re.I,
)

_COUPON_NON_NAME_TOKENS = frozenset({
    "offer",
    "offers",
    "bid",
    "bids",
    "firm",
    "ytm",
    "yield",
    "lvl",
    "level",
    "only",
    "done",
    "at",
    "or",
    "and",
    "for",
    "to",
    "rate",
    "price",
})

_NON_ISSUER_FALLBACK_TOKENS = frozenset({
    "sdl",
    "gs",
    "gsec",
    "g-sec",
    "goi",
    "tbill",
    "t-bill",
    "tbills",
    "t-bills",
    "sgs",
    "ncd",
    "cp",
    "cd",
    "ptc",
    "bond",
    "bonds",
    "person",
    "contact",
    "user",
    "client",
    "desk",
    "offer",
    "offers",
    "bid",
    "bids",
    "yield",
    "ytm",
    "level",
    "lvl",
    "rate",
    "price",
    "at",
    "firm",
    "only",
    "done",
})

_QUANTITY_UNIT_INR_SCALE = {
    "cr": 10_000_000.0,
    "crs": 10_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "l": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "mm": 1_000_000.0,
    "mn": 1_000_000.0,
    "million": 1_000_000.0,
    "millions": 1_000_000.0,
}


def quantity_to_inr(value: Optional[float], unit: Optional[str]) -> Optional[float]:
    if value is None or not unit:
        return None
    scale = _QUANTITY_UNIT_INR_SCALE.get(unit.strip().casefold())
    if scale is None:
        return None
    return float(value) * scale


def quantities_match(
    q1: Optional[float],
    u1: Optional[str],
    q2: Optional[float],
    u2: Optional[str],
) -> bool:
    if q1 is None or q2 is None:
        return False
    inr1 = quantity_to_inr(q1, u1)
    inr2 = quantity_to_inr(q2, u2)
    if inr1 is not None and inr2 is not None:
        tolerance = max(1.0, 1e-4 * max(abs(inr1), abs(inr2)))
        return abs(inr1 - inr2) <= tolerance
    if u1 and u2 and u1.strip().casefold() != u2.strip().casefold():
        return False
    return abs(q1 - q2) <= 0.001

_IMPLICIT_COUPON_RE = re.compile(
    rf"\b(?P<rate>\d{{1,2}}\.\d{{1,4}})\s+"
    rf"(?P<inst>(?<!\w)(?:{_INSTRUMENT_ALIAS_PATTERN})(?!\w))",
    re.I,
)

_SELL_ACTION_RE = re.compile(
    r"\b(?:selling|sell|offer|offering|axe\s+to\s+sell|i\s+have|dena\s+hai|can\s+sell)\b",
    re.I,
)
_BUY_ACTION_RE = re.compile(
    r"\b(?:buying|buy|bid|bidding|looking\s+to\s+buy|looking\s+for|looking|need|required|wanted|lena\s+hai|can\s+take|want\s+to\s+buy)\b",
    re.I,
)
_TWO_WAY_ACTION_RE = re.compile(
    r"\b(?:two\s*way|two-way|both\s+sides|2-way)\b",
    re.I,
)

_PRICE_INQUIRY_RE = re.compile(
    r"\b(?:price\s*\??|what\s+is\s+the\s+price|rate\s*\??|bhav\s*\??|level\s*\??|quote\s*\??|lvl\s*\??)\b",
    re.I,
)
_COUNTEROFFER_RE = re.compile(
    r"\b(?:can\s+you\s+do|can\s+do\s*@|meet\s+at|counter|too\s+high|too\s+low|tighten|kam\s+karo)\b|"
    r"(?<![\d.])\d{1,2}\.\d{1,4}\s*\?",
    re.I,
)
_CONFIRMATION_RE = re.compile(
    r"\b(?:done|deal\s+done|trade\s+done|done\s+deal|confirmed|confirming|deal\s+confirmed|"
    r"booked|executed|done\s+hai|ho\s+gaya|sauda\s+done|pakka|pakka\s+hai|done\s*@|done\s+at)\b",
    re.I,
)
_REJECTION_RE = re.compile(
    r"\b(?:cancel|cancelled|canceled|pass|no\s+sir|nahi\s+chahiye|rehne\s+do|deal\s+cancel|drop\s+it)\b",
    re.I,
)

# --------------------------------------------------------------------------
# INDUSTRY, CREDIT RATING, TENOR & SPREAD PATTERNS
# --------------------------------------------------------------------------

_RATING_AGENCY_PREFIX = r"(?i:CRISIL|ICRA|CARE|IND(?:\s+RATINGS)?|INDIA\s+RATINGS|BRICKWORK|ACUITE|BWR)"
_MULTI_CHAR_RATING_TIERS = r"(?i:AAA|AA\+|AA\-|AA|A\+|A\-|BBB\+|BBB\-|BBB|A1\+|A1|SOV|SOVEREIGN)"

_CREDIT_RATING_RE = re.compile(
    rf"\b(?:{_RATING_AGENCY_PREFIX}\s+)?(?P<rating>{_MULTI_CHAR_RATING_TIERS})(?![A-Za-z0-9+-])(?:\s+(?i:rated|rating|paper))?|"
    rf"\b(?i:rated|rating)\s*[:=]?\s*(?:{_RATING_AGENCY_PREFIX}\s+)?(?P<rating2>{_MULTI_CHAR_RATING_TIERS}|[Aa])(?![A-Za-z0-9+-])|"
    rf"\b(?:{_RATING_AGENCY_PREFIX})\s+(?P<rating3>{_MULTI_CHAR_RATING_TIERS}|[Aa])(?![A-Za-z0-9+-])|"
    rf"\b(?P<rating4>A)(?![A-Za-z0-9+-])(?=\s+(?:(?:19|20|21)\d{{2}}\b|(?i:rated|rating|paper)\b)|[,.;:)\]]|$)",
)

_TENOR_RE = re.compile(
    r"\b(?P<val>\d{1,2}(?:\.\d{1,2})?)\s*(?:-|–|\s)?(?:y|yr|yrs|year|years)\s*(?:tenor|residual|duration|paper)?\b",
    re.I,
)

_SPREAD_RE = re.compile(
    r"\b(?:spread|sprd|over\s+g-?sec|over\s+benchmark)?\s*(?:\+|plus)?\s*(?P<bps>\d{1,3})\s*(?:bps|bp)\b|"
    r"\b(?:\+|plus)\s*(?P<bps2>\d{1,3})\s*(?:over\s+(?:g-?sec|benchmark|tbill))\b",
    re.I,
)

_SETTLEMENT_RE = re.compile(
    r"\b(?:t\s*\+\s*[012]|t[012]|value\s+(?:today|tomorrow|date|\d{1,2})|settlement|val\s+date|same\s+day|cash|tom|spot|aaj|kal|parso)\b",
    re.I,
)


# --------------------------------------------------------------------------
# 2. FEATURE EXTRACTION FUNCTION
# --------------------------------------------------------------------------

def _strip_settlement_segments_for_maturity(text: str) -> str:
    """Mask settlement date clauses so settlement dates are not parsed as maturity dates."""
    def _mask(match: re.Match[str]) -> str:
        segment = match.group(0)
        if re.search(r"\b(?:maturity|maturing|mat|due)\b", segment, re.I):
            return segment
        return " " * len(segment)
    return _SETTLEMENT_SEGMENT_RE.sub(_mask, text)


def _strip_spans(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    """Replace matched character spans with spaces while preserving offsets."""
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for idx in range(max(0, start), min(len(chars), end)):
            chars[idx] = " "
    return "".join(chars)


def extract_bond_features(message: Mapping[str, Any]) -> MessageBondFeatures:
    """
    Deterministically extract bond features, financial negotiation terms,
    and conversational intent from a single raw WhatsApp message.
    """
    message_id = str(message.get("message_id") or "")
    sender = str(message.get("sender") or "").strip()
    raw_text = str(message.get("message_text") or "").strip()
    timestamp = message.get("timestamp")
    reply_to_id = message.get("reply_to_message_id") or message.get("replying_to_id")
    reply_to_text = message.get("replying_to") or message.get("replying_to_text")
    direction = str(message.get("direction") or "").strip().upper() or None
    is_own_value = message.get("is_own")
    is_own = is_own_value if isinstance(is_own_value, bool) else None
    if str(message.get("chat_type") or "").upper() == "PRIVATE":
        if is_own or direction == "OUTGOING":
            sender = "ME"

    # 1. Noise / Chit-Chat Detection
    is_noise = False
    if any(pat.search(raw_text) for pat in _CHITCHAT_PATTERNS):
        is_noise = True

    # 2. ISIN Extraction via existing isin_utils
    isin_candidate: Optional[str] = None
    if raw_text:
        isin_res = extract_isin_from_message(raw_text, message_id=message_id)
        if (
            isin_res.normalized_identifier
            and is_valid_isin(isin_res.normalized_identifier)
        ):
            isin_candidate = isin_res.normalized_identifier

    # 3. Instrument Identification
    instrument: Optional[str] = None
    for pat, inst_type in _INSTRUMENT_PATTERNS:
        if pat.search(raw_text):
            instrument = inst_type
            break

    # 4. Issuer Identification
    issuer: Optional[str] = None
    for pat, canonical_name in _ISSUER_REGEXES:
        if pat.search(raw_text):
            issuer = canonical_name
            break
    if issuer is None:
        issuer_match = re.search(
            r"\bIssuer\s+([A-Za-z][A-Za-z0-9]*(?:\s+[A-Za-z][A-Za-z0-9]*){0,2})",
            raw_text,
            re.I,
        )
        if issuer_match:
            issuer = issuer_match.group(1).strip()
    if issuer is None:
        coupon_to_maturity = re.search(
            r"\b(\d+(?:\.\d+)?)\s*%\s+([A-Za-z][A-Za-z0-9 &/-]+?)\s+\b(?:\d{4}|[A-Za-z]+\s+\d{2})\b",
            raw_text,
            re.I,
        )
        if coupon_to_maturity:
            candidate_issuer = coupon_to_maturity.group(2).strip()
            candidate_tokens = [
                tok.casefold()
                for tok in re.split(r"[\s/-]+", candidate_issuer)
                if tok
            ]
            if candidate_tokens and not all(
                tok in _NON_ISSUER_FALLBACK_TOKENS for tok in candidate_tokens
            ):
                issuer = candidate_issuer

    # 5. Maturity Detection (Year or full date, excluding settlement-date clauses)
    maturity: Optional[str] = None
    maturity_scan_text = _strip_settlement_segments_for_maturity(raw_text)
    mat_date_match = _MATURITY_DATE_RE.search(maturity_scan_text)
    if mat_date_match:
        try:
            parsed_maturity = parse_reference_maturity_date(mat_date_match.group(0))
            maturity = parsed_maturity.isoformat() if parsed_maturity else None
        except ValueError:
            pass
    if maturity is None:
        norm_mat = normalize_maturity(maturity_scan_text)
        if norm_mat.get("maturity_date"):
            maturity = norm_mat["maturity_date"]
        elif norm_mat.get("maturity_ym"):
            maturity = norm_mat["maturity_ym"]
    if maturity is None:
        mat_match = _MATURITY_YEAR_RE.search(maturity_scan_text)
        if mat_match:
            maturity = mat_match.group("year")

    # 6. Coupon Rate Detection (before yield extraction so coupons are never treated as yields)
    coupon_rate: Optional[float] = None
    coupon_spans: List[Tuple[int, int]] = []
    coupon_labeled = _COUPON_LABELED_RE.search(raw_text)
    if coupon_labeled:
        try:
            coupon_rate = float(coupon_labeled.group("rate"))
            coupon_spans.append(coupon_labeled.span("rate"))
        except ValueError:
            pass
    coupon_in_name = _COUPON_IN_NAME_RE.search(raw_text)
    if (
        coupon_in_name
        and coupon_in_name.group("name").casefold() not in _COUPON_NON_NAME_TOKENS
    ):
        try:
            if coupon_rate is None:
                coupon_rate = float(coupon_in_name.group("rate"))
            coupon_spans.append((coupon_in_name.start("rate"), coupon_in_name.end("rate") + 1))
        except ValueError:
            pass
    if coupon_rate is None:
        implicit_match = _IMPLICIT_COUPON_RE.search(raw_text)
        if implicit_match:
            try:
                coupon_rate = float(implicit_match.group("rate"))
                coupon_spans.append(implicit_match.span("rate"))
            except ValueError:
                pass

    # 7. Quantity Extraction via existing normalize.py
    quantity: Optional[float] = None
    quantity_unit: Optional[str] = None
    quantity_match = re.search(
        r"(?<![\w.])(?:rs\.?\s*)?"
        r"(\d+(?:\.\d+)?)\s*(crs?|crores?|lacs?|lakhs?|mm|mn|millions?)\b",
        raw_text,
        re.I,
    )
    if quantity_match:
        quantity = float(quantity_match.group(1))
        raw_unit = quantity_match.group(2).casefold()
        quantity_unit = {
            "cr": "Cr",
            "crs": "Cr",
            "crore": "Crore",
            "crores": "Crore",
            "lac": "Lac",
            "lacs": "Lacs",
            "lakh": "Lakh",
            "lakhs": "Lakh",
            "mm": "MM",
            "mn": "MM",
            "million": "MM",
            "millions": "MM",
        }.get(raw_unit, quantity_match.group(2))

    # 8. Separate explicit price, coupon, and yield/rate quotes
    yield_value: Optional[float] = None
    price_value: Optional[float] = None
    price_spans: List[Tuple[int, int]] = []

    explicit_price_match = re.search(
        r"\b(?:clean\s+)?price\b\s*(?:is|at|of|:|=)?\s*(\d{1,3}(?:\.\d{1,4})?)(?!\s*%)\b",
        raw_text,
        re.I,
    )
    if explicit_price_match:
        try:
            p_val = float(explicit_price_match.group(1))
            if 1.0 <= p_val <= 300.0:
                price_value = p_val
                price_spans.append(explicit_price_match.span())
        except ValueError:
            pass
    if price_value is None:
        at_price_match = re.search(r"\b(?:at|@)\s*[:=]?\s*(\d{2,3}(?:\.\d{1,4})?)\b", raw_text, re.I)
        if at_price_match:
            try:
                p_val = float(at_price_match.group(1))
                if 50.0 <= p_val <= 200.0:
                    price_value = p_val
                    price_spans.append(at_price_match.span())
            except ValueError:
                pass

    yield_scan_text = _strip_spans(raw_text, coupon_spans + price_spans)
    yc_res = normalize_yield_coupon(yield_scan_text)
    if yc_res.get("yields"):
        # Take the primary explicit yield quote
        yield_value = float(yc_res["yields"][-1])
    elif yc_res.get("two_way_quotes"):
        yield_value = float(yc_res["two_way_quotes"][0]["values"][0])

    if yield_value is None:
        # Check yield cues with optional connector/approx qualifier (never treat 'price' as yield)
        cued_yield_match = re.search(
            r"\b(?:bid|offer|lvl|level|yield|ytm|rate|bhav|at|@)\s*(?:is|at|:|=)?\s*"
            r"(?:(?:approximately|approx\.?|around|about|roughly|nearly|~)\s*)?(\d{1,2}\.\d{1,4})\b",
            yield_scan_text,
            re.I,
        )
        if cued_yield_match:
            try:
                candidate_yield = float(cued_yield_match.group(1))
                if 3.0 <= candidate_yield <= 25.0:
                    yield_value = candidate_yield
            except ValueError:
                pass

    if yield_value is None:
        # Check for standalone decimal rate (e.g. "7.25", "7.245?", "6.795 done")
        standalone_match = re.search(
            r"(?:^|[^\d.])(?P<val>\d{1,2}\.\d{1,4})(?:\s*%|\s*\?|\s+done|\s*$)",
            yield_scan_text,
            re.I,
        )
        if standalone_match:
            try:
                candidate_yield = float(standalone_match.group("val"))
                if 3.0 <= candidate_yield <= 25.0:
                    yield_value = candidate_yield
            except ValueError:
                pass
    if yield_value is None:
        agreeing_yield = re.search(
            r"(?:^|[^\d.])(?P<val>\d{1,2}\.\d{1,4})"
            r"(?:\s*(?:works|final|ok|okay|done|confirmed|accept|close))\b",
            yield_scan_text,
            re.I,
        )
        if agreeing_yield:
            candidate_yield = float(agreeing_yield.group("val"))
            if 3.0 <= candidate_yield <= 25.0:
                yield_value = candidate_yield

    # If coupon wasn't found above, check normalize_yield_coupon coupons
    if coupon_rate is None and yc_res.get("coupons"):
        coupon_rate = float(yc_res["coupons"][0]["value"])

    # 8b. Credit Rating Detection (e.g. AAA, AA+, AA-, SOV, CRISIL AAA, ICRA AA+)
    credit_rating: Optional[str] = None
    rating_match = _CREDIT_RATING_RE.search(raw_text)
    if rating_match:
        matched_str = (
            rating_match.group("rating")
            or rating_match.group("rating2")
            or rating_match.group("rating3")
            or rating_match.group("rating4")
        )
        if matched_str:
            norm_rating = matched_str.strip().upper()
            if norm_rating == "SOVEREIGN":
                norm_rating = "SOV"
            credit_rating = norm_rating

    # 8c. Tenor Detection (e.g. 5y, 10y, 3 yr, 2.5y tenor)
    tenor: Optional[str] = None
    tenor_match = _TENOR_RE.search(raw_text)
    if tenor_match:
        try:
            val = float(tenor_match.group("val"))
            if val <= 40.0:  # Valid bond tenor up to 40 years
                tenor = f"{int(val) if val.is_integer() else val}Y"
        except (ValueError, TypeError):
            pass

    # 8d. Industry / Sector Identification
    industry: Optional[str] = None
    for pat, ind_type in _EXPLICIT_INDUSTRY_PATTERNS:
        if pat.search(raw_text):
            industry = ind_type
            break
    if industry is None and issuer and issuer in _ISSUER_INDUSTRY_MAP:
        industry = _ISSUER_INDUSTRY_MAP[issuer]
    elif industry is None and instrument and _INSTRUMENT_INDUSTRIES.get(instrument):
        industry = _INSTRUMENT_INDUSTRIES[instrument][0]

    # 8e. Spread Detection (e.g. +25 bps, spread 35bps, G-sec + 40)
    spread: Optional[float] = None
    spread_raw: Optional[str] = None
    spread_match = _SPREAD_RE.search(raw_text)
    if spread_match:
        try:
            bps_val = float(spread_match.group("bps") or spread_match.group("bps2"))
            spread = bps_val
            spread_raw = f"+{int(bps_val)} bps"
        except (ValueError, TypeError):
            pass

    # 8f. Settlement Detection (e.g. T+0, T+1, T+2, value date, same day)
    settlement: Optional[str] = None
    settlement_date: Optional[str] = None
    settlement_text: Optional[str] = None
    settle_match = _SETTLEMENT_RE.search(raw_text)
    if settle_match:
        settlement_text = settle_match.group(0)
        try:
            base_dt = datetime.fromisoformat(str(timestamp)) if timestamp else datetime.now()
        except (ValueError, TypeError):
            base_dt = datetime.now()
        settle_res = resolve_settlement(raw_text, base_dt)
        settlement = settle_res.get("label")
        settlement_date = settle_res.get("settlement_date")

    # 9. Action / Explicit Roles / Trading Intent
    explicit_buyer: Optional[str] = None
    explicit_seller: Optional[str] = None
    buyer_match = _EXPLICIT_BUYER_RE.search(raw_text)
    if buyer_match:
        explicit_buyer = buyer_match.group("name").strip()
    seller_match = _EXPLICIT_SELLER_RE.search(raw_text)
    if seller_match:
        explicit_seller = seller_match.group("name").strip()

    action: Optional[str] = None
    if _TWO_WAY_ACTION_RE.search(raw_text):
        action = "TWO_WAY"
    elif _SELL_ACTION_RE.search(raw_text):
        action = "SELL"
    elif _BUY_ACTION_RE.search(raw_text):
        action = "BUY"
    elif _PRICE_INQUIRY_RE.search(raw_text):
        action = "INQUIRY"

    # Evaluate whether message has identifiable bond negotiation content
    has_bond_terms = bool(
        isin_candidate
        or (quantity is not None)
        or (yield_value is not None)
        or (price_value is not None)
        or (spread is not None)
        or (settlement is not None)
        or (settlement_date is not None)
        or (maturity is not None)
        or (coupon_rate is not None)
        or (credit_rating is not None)
        or (tenor is not None)
        or (explicit_buyer is not None)
        or (explicit_seller is not None)
        or (instrument and (maturity or coupon_rate or quantity or tenor))
        or (issuer and (maturity or coupon_rate or quantity or tenor or credit_rating or industry))
        or (action in ("BUY", "SELL", "TWO_WAY") and (quantity or yield_value or maturity or tenor or spread or settlement))
    )

    # 10. Linguistic Lifecycle Event via lifecycle.py
    lifecycle_event = classify_message_lifecycle_event(
        raw_text,
        message_id=message_id,
        reply_to_message_id=reply_to_id,
        timestamp=timestamp,
        has_trade_terms=has_bond_terms,
    )
    lifecycle_type = lifecycle_event.event_type.value

    # Supplement rejection cues from lexicon (pass, no requirement, etc.)
    if lifecycle_type in ("NO_LIFECYCLE_CHANGE", "AMBIGUOUS"):
        if _REJECTION_RE.search(raw_text):
            lifecycle_type = "TRADE_REJECTED"
        elif _CONFIRMATION_RE.search(raw_text) and has_bond_terms and "?" not in raw_text:
            lifecycle_type = "DEAL_CONFIRMED"

    if has_bond_terms or reply_to_id or isin_candidate:
        is_noise = False

    return MessageBondFeatures(
        message_id=message_id,
        sender=sender,
        message_text=raw_text,
        timestamp=str(timestamp) if timestamp else None,
        reply_to_message_id=reply_to_id,
        reply_to_text=reply_to_text,
        direction=direction,
        is_own=is_own,
        isin=isin_candidate,
        issuer=issuer,
        instrument=instrument,
        industry=industry,
        maturity=maturity,
        tenor=tenor,
        coupon_rate=coupon_rate,
        credit_rating=credit_rating,
        quantity=quantity,
        quantity_unit=quantity_unit,
        price=price_value,
        yield_value=yield_value,
        spread=spread,
        spread_raw=spread_raw,
        settlement=settlement,
        settlement_date=settlement_date,
        settlement_text=settlement_text,
        action=action,
        explicit_buyer=explicit_buyer,
        explicit_seller=explicit_seller,
        has_bond_terms=has_bond_terms,
        is_noise=is_noise,
        lifecycle_event_type=lifecycle_type,
    )


# --------------------------------------------------------------------------
# 3. FINGERPRINT & CONFLICT DETECTION
# --------------------------------------------------------------------------

def _normalize_subject_dimension(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def compute_subject_fingerprint(
    features: MessageBondFeatures | DealTerms,
) -> str:
    """
    Generate a normalized, deterministic identity fingerprint for a bond deal.
    """
    if features.isin:
        return f"ISIN:{_normalize_subject_dimension(features.isin).replace(' ', '').upper()}"

    dimensions = (
        ("INSTRUMENT", features.instrument),
        ("ISSUER", features.issuer),
        ("INDUSTRY", getattr(features, "industry", None)),
        ("CREDIT_RATING", getattr(features, "credit_rating", None)),
        ("MATURITY", features.maturity),
        ("TENOR", getattr(features, "tenor", None)),
    )
    parts = [
        f"{name}={_normalize_subject_dimension(value).upper()}"
        for name, value in dimensions
        if value is not None and str(value).strip()
    ]
    if parts:
        return f"BOND:{':'.join(parts)}"
    return "BOND:UNKNOWN"


def _parse_maturity_tuple(value: Any) -> Optional[Tuple[int, Optional[int], Optional[int]]]:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    year_only = re.fullmatch(r"(19|20|21)\d{2}", raw)
    if year_only:
        return int(raw), None, None
    ym_match = re.fullmatch(r"((?:19|20|21)\d{2})[-/](\d{1,2})", raw)
    if ym_match:
        return int(ym_match.group(1)), int(ym_match.group(2)), None
    iso_match = re.fullmatch(r"((?:19|20|21)\d{2})[-/](\d{1,2})[-/](\d{1,2})", raw)
    if iso_match:
        return int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
    norm = normalize_maturity(raw)
    if norm.get("maturity_date"):
        parts = norm["maturity_date"].split("-")
        return int(parts[0]), int(parts[1]), int(parts[2])
    if norm.get("maturity_ym"):
        parts = norm["maturity_ym"].split("-")
        return int(parts[0]), int(parts[1]), None
    try:
        parsed = parse_reference_maturity_date(raw)
        return (parsed.year, parsed.month, parsed.day) if parsed else None
    except ValueError:
        return None


def _maturities_compatible(first: Any, second: Any) -> bool:
    if first is None or second is None:
        return True
    p1 = _parse_maturity_tuple(first)
    p2 = _parse_maturity_tuple(second)
    if p1 is None or p2 is None:
        return _normalize_subject_dimension(first) == _normalize_subject_dimension(second)
    y1, m1, d1 = p1
    y2, m2, d2 = p2
    if y1 != y2:
        return False
    if m1 is not None and m2 is not None and m1 != m2:
        return False
    if d1 is not None and d2 is not None and d1 != d2:
        return False
    return True


def _is_more_specific_maturity(incoming: Any, established: Any) -> bool:
    if not _maturities_compatible(incoming, established):
        return False
    p_in = _parse_maturity_tuple(incoming)
    p_est = _parse_maturity_tuple(established)
    if p_in is None or p_est is None:
        return False
    in_precision = sum(part is not None for part in p_in)
    est_precision = sum(part is not None for part in p_est)
    return in_precision > est_precision


def _check_hard_conflicts(
    features: MessageBondFeatures,
    stack: DealStack,
) -> Tuple[bool, Optional[str]]:
    """
    Check if a message directly contradicts an active deal stack's identity.
    Rule: A different bond identity is strong evidence of a separate deal.
    """
    dimensions = (
        ("ISIN", features.isin, stack.isin or stack.terms.isin),
        ("instrument", features.instrument, stack.instrument or stack.terms.instrument),
        ("issuer", features.issuer, stack.issuer or stack.terms.issuer),
        ("industry sector", features.industry, stack.industry or stack.terms.industry),
        (
            "credit rating",
            features.credit_rating,
            stack.credit_rating or stack.terms.credit_rating,
        ),
        ("tenor", features.tenor, stack.tenor or stack.terms.tenor),
    )
    for dimension, incoming, established in dimensions:
        if (
            incoming is not None
            and established is not None
            and _normalize_subject_dimension(incoming)
            != _normalize_subject_dimension(established)
        ):
            return (
                True,
                f"Differing {dimension}: '{incoming}' vs stack '{established}'",
            )

    established_maturity = stack.maturity or stack.terms.maturity
    if (
        features.maturity is not None
        and established_maturity is not None
        and not _maturities_compatible(features.maturity, established_maturity)
    ):
        return (
            True,
            f"Differing maturity: '{features.maturity}' vs stack '{established_maturity}'",
        )

    established_coupon = stack.coupon_rate if stack.coupon_rate is not None else stack.terms.coupon_rate
    if (
        features.coupon_rate is not None
        and established_coupon is not None
        and abs(features.coupon_rate - established_coupon) > 0.01
    ):
        return (
            True,
            f"Differing coupon rate: '{features.coupon_rate}%' vs stack '{established_coupon}%'",
        )

    return False, None


# --------------------------------------------------------------------------
# 4. CANDIDATE STACK SCORING (8-TIER HIERARCHY)
# --------------------------------------------------------------------------

def score_stack_candidate(
    features: MessageBondFeatures,
    stack: DealStack,
) -> CandidateMatchScore:
    """
    Calculate deterministic match score between a message and a single deal stack
    using the 8-tier evidence hierarchy.
    """
    reasons: List[str] = []
    breakdown: Dict[str, float] = {}

    # Check for hard conflict first
    is_conflict, conflict_reason = _check_hard_conflicts(features, stack)
    if is_conflict:
        return CandidateMatchScore(
            stack_id=stack.stack_id,
            total_score=0.0,
            breakdown={},
            reasons=[conflict_reason or "Hard bond identity conflict"],
            is_conflicting_bond=True,
            conflict_reason=conflict_reason,
        )

    # ----------------------------------------------------------------------
    # Tier 1: Explicit WhatsApp reply-to relationship (Decisive)
    # ----------------------------------------------------------------------
    stack_msg_ids = {m.message_id for m in stack.messages}
    if features.reply_to_message_id and features.reply_to_message_id in stack_msg_ids:
        breakdown[EvidenceTier.REPLY_TO.value] = 1.0
        reasons.append(f"Explicit reply to message {features.reply_to_message_id} in stack")
        return CandidateMatchScore(
            stack_id=stack.stack_id,
            total_score=1.0,
            breakdown=breakdown,
            reasons=reasons,
            is_conflicting_bond=False,
        )

    if features.reply_to_text:
        # Check snippet match in stack messages
        clean_reply = features.reply_to_text.strip().casefold()
        for msg in stack.messages:
            clean_msg = msg.message_text.strip().casefold()
            if clean_reply in clean_msg or clean_msg in clean_reply:
                breakdown[EvidenceTier.REPLY_TO.value] = 0.95
                reasons.append("Reply text matches message in stack")
                return CandidateMatchScore(
                    stack_id=stack.stack_id,
                    total_score=0.95,
                    breakdown=breakdown,
                    reasons=reasons,
                    is_conflicting_bond=False,
                )

    # ----------------------------------------------------------------------
    # Tier 2: Exact ISIN match (+0.50)
    # ----------------------------------------------------------------------
    if features.isin and stack.isin and features.isin == stack.isin:
        breakdown[EvidenceTier.EXACT_ISIN.value] = 0.50
        reasons.append(f"Exact ISIN match ({features.isin})")

    # ----------------------------------------------------------------------
    # Tier 3: Instrument & Issuer identity (+0.20 to +0.40)
    # ----------------------------------------------------------------------
    inst_issuer_score = 0.0
    stack_instrument = stack.instrument or stack.terms.instrument
    stack_issuer = stack.issuer or stack.terms.issuer
    if features.instrument and stack_instrument:
        if _normalize_subject_dimension(features.instrument) == _normalize_subject_dimension(stack_instrument):
            inst_issuer_score += 0.20
            reasons.append(f"Instrument match ({features.instrument})")
    elif features.instrument or stack_instrument:
        inst_issuer_score += 0.03
        reasons.append("Partial instrument identity evidence")

    if features.issuer and stack_issuer:
        if _normalize_subject_dimension(features.issuer) == _normalize_subject_dimension(stack_issuer):
            inst_issuer_score += 0.20
            reasons.append(f"Issuer match ({features.issuer})")
    elif features.issuer or stack_issuer:
        inst_issuer_score += 0.03
        reasons.append("Partial issuer identity evidence")

    stack_industry = stack.industry or stack.terms.industry
    if features.industry and stack_industry:
        if _normalize_subject_dimension(features.industry) == _normalize_subject_dimension(stack_industry):
            inst_issuer_score += 0.10
            reasons.append(f"Industry sector match ({features.industry})")
    elif features.industry or stack_industry:
        inst_issuer_score += 0.03
        reasons.append("Partial industry identity evidence")

    if inst_issuer_score > 0:
        breakdown[EvidenceTier.INSTRUMENT_ISSUER.value] = round(min(inst_issuer_score, 0.40), 2)

    # ----------------------------------------------------------------------
    # Tier 4: Maturity, coupon, rating similarity (+0.15 to +0.35)
    # ----------------------------------------------------------------------
    maturity_coupon_score = 0.0
    stack_maturity = stack.maturity or stack.terms.maturity
    if features.maturity and stack_maturity:
        if _maturities_compatible(features.maturity, stack_maturity):
            maturity_coupon_score += 0.20
            reasons.append(f"Maturity match ({features.maturity})")
    elif features.maturity or stack_maturity:
        maturity_coupon_score += 0.03
        reasons.append("Partial maturity identity evidence")

    if features.coupon_rate is not None and stack.coupon_rate is not None:
        if abs(features.coupon_rate - stack.coupon_rate) <= 0.01:
            maturity_coupon_score += 0.15
            reasons.append(f"Coupon match ({features.coupon_rate}%)")
    elif features.coupon_rate is not None and stack.coupon_rate is None:
        maturity_coupon_score += 0.05

    stack_rating = stack.credit_rating or stack.terms.credit_rating
    if features.credit_rating and stack_rating:
        if _normalize_subject_dimension(features.credit_rating) == _normalize_subject_dimension(stack_rating):
            maturity_coupon_score += 0.10
            reasons.append(f"Credit rating match ({features.credit_rating})")
    elif features.credit_rating or stack_rating:
        maturity_coupon_score += 0.03
        reasons.append("Partial credit rating identity evidence")

    stack_tenor = stack.tenor or stack.terms.tenor
    if features.tenor and stack_tenor:
        if _normalize_subject_dimension(features.tenor) == _normalize_subject_dimension(stack_tenor):
            maturity_coupon_score += 0.15
            reasons.append(f"Tenor match ({features.tenor})")
    elif features.tenor or stack_tenor:
        maturity_coupon_score += 0.03
        reasons.append("Partial tenor identity evidence")

    if maturity_coupon_score > 0:
        breakdown[EvidenceTier.MATURITY_COUPON_RATING.value] = round(min(maturity_coupon_score, 0.35), 2)

    # ----------------------------------------------------------------------
    # Tier 5: Buyer/seller or counterparty continuity (+0.15 to +0.20)
    # ----------------------------------------------------------------------
    stack_counterparties = set(stack.terms.counterparties) | {m.sender for m in stack.messages if m.sender}
    if features.sender and features.sender in stack_counterparties:
        breakdown[EvidenceTier.COUNTERPARTY_CONTINUITY.value] = 0.20
        reasons.append(f"Sender '{features.sender}' is an existing stack counterparty")
    elif len(stack_counterparties) == 1 and features.sender:
        # A new counterparty answering an initial single-party quote/axe
        breakdown[EvidenceTier.COUNTERPARTY_CONTINUITY.value] = 0.15
        reasons.append(f"Counterparty '{features.sender}' engaging open quote")

    # ----------------------------------------------------------------------
    # Tier 6: Transaction intent & negotiation continuity (+0.20 to +0.35)
    # ----------------------------------------------------------------------
    raw_lower = features.message_text.casefold()
    last_msg = stack.messages[-1].message_text.casefold() if stack.messages else ""
    is_sender_in_stack = bool(features.sender and features.sender in stack_counterparties)

    negotiation_continuity = 0.0
    if _PRICE_INQUIRY_RE.search(raw_lower):
        if _SELL_ACTION_RE.search(last_msg) or _BUY_ACTION_RE.search(last_msg) or stack.terms.action:
            negotiation_continuity = 0.25
            reasons.append("Price inquiry responding to open quote")
    elif _COUNTEROFFER_RE.search(raw_lower):
        if is_sender_in_stack or len(stack_counterparties) <= 2:
            negotiation_continuity = 0.25
            reasons.append("Counteroffer continuing negotiation")
    elif _CONFIRMATION_RE.search(raw_lower):
        if is_sender_in_stack or len(stack_counterparties) <= 2:
            negotiation_continuity = 0.25
            reasons.append("Confirmation closing active negotiation")
    elif _REJECTION_RE.search(raw_lower):
        if is_sender_in_stack or len(stack_counterparties) <= 2:
            negotiation_continuity = 0.25
            reasons.append("Rejection or cancellation of active negotiation")
    elif features.yield_value is not None or features.price is not None:
        if is_sender_in_stack:
            if _PRICE_INQUIRY_RE.search(last_msg):
                negotiation_continuity = 0.35
                reasons.append("Price quote answering direct counterparty inquiry")
            else:
                negotiation_continuity = 0.25
                reasons.append("Level/quote supplied by counterparty in ongoing negotiation")
        elif _PRICE_INQUIRY_RE.search(last_msg):
            negotiation_continuity = 0.25
            reasons.append("Level/quote supplied in response to inquiry")
    elif features.quantity is not None and is_sender_in_stack:
        negotiation_continuity = 0.20
        reasons.append("Quantity specification continuing negotiation")
    elif features.settlement is not None:
        if is_sender_in_stack or len(stack_counterparties) <= 2:
            negotiation_continuity = 0.25
            reasons.append(f"Settlement specification ({features.settlement}) continuing negotiation")

    if negotiation_continuity > 0:
        breakdown[EvidenceTier.NEGOTIATION_CONTINUITY.value] = negotiation_continuity

    # ----------------------------------------------------------------------
    # Tier 7: Quantity, price and yield continuity (+0.10 to +0.20)
    # ----------------------------------------------------------------------
    terms_continuity = 0.0
    if features.quantity is not None and stack.terms.quantity is not None:
        if quantities_match(
            features.quantity,
            features.quantity_unit,
            stack.terms.quantity,
            stack.terms.quantity_unit,
        ):
            terms_continuity += 0.10
            reasons.append(f"Quantity match ({features.quantity})")
    elif features.quantity is not None and stack.terms.quantity is None and features.sender in stack_counterparties:
        terms_continuity += 0.15
        reasons.append(f"Quantity {features.quantity} supplied for stack")

    if features.yield_value is not None and stack.terms.yield_value is not None:
        # Check yield proximity (within 25 bps is typical counteroffer range)
        if abs(features.yield_value - stack.terms.yield_value) <= 0.25:
            terms_continuity += 0.15
            reasons.append(f"Yield {features.yield_value}% in negotiation range of {stack.terms.yield_value}%")
        elif abs(features.yield_value - stack.terms.yield_value) > 1.5:
            # Yield is wildly different (>150 bps) without explanation - slight deduction
            terms_continuity -= 0.15
    elif features.yield_value is not None and stack.terms.yield_value is None and is_sender_in_stack:
        terms_continuity += 0.15
        reasons.append(f"Yield {features.yield_value}% supplied for stack")

    if features.price is not None and stack.terms.price is not None:
        if abs(features.price - stack.terms.price) <= 1.0:
            terms_continuity += 0.15
            reasons.append(f"Price {features.price} near {stack.terms.price}")

    if features.spread is not None and stack.terms.spread is not None:
        if abs(features.spread - stack.terms.spread) <= 5.0:
            terms_continuity += 0.10
            reasons.append(f"Spread match ({features.spread} bps)")
    elif features.spread is not None and stack.terms.spread is None and is_sender_in_stack:
        terms_continuity += 0.10
        reasons.append(f"Spread {features.spread} bps supplied for stack")

    if features.settlement is not None:
        if stack.terms.settlement and features.settlement.upper() == stack.terms.settlement.upper():
            terms_continuity += 0.10
            reasons.append(f"Settlement match ({features.settlement})")
        elif not stack.terms.settlement and is_sender_in_stack:
            terms_continuity += 0.10
            reasons.append(f"Settlement {features.settlement} supplied for stack")

    if terms_continuity != 0.0:
        breakdown[EvidenceTier.TERMS_CONTINUITY.value] = round(max(-0.20, min(terms_continuity, 0.25)), 2)

    # ----------------------------------------------------------------------
    # Tier 8: Time proximity as supporting evidence only (+0.03 to +0.05)
    # ----------------------------------------------------------------------
    time_score = 0.0
    if features.timestamp and stack.last_activity_at:
        try:
            feat_dt = datetime.fromisoformat(features.timestamp)
            stack_dt = datetime.fromisoformat(stack.last_activity_at)
            delta_seconds = abs((feat_dt - stack_dt).total_seconds())

            if delta_seconds <= 300:  # <= 5 mins
                time_score = 0.05
                reasons.append("High time proximity (<= 5 mins)")
            elif delta_seconds <= 900:  # <= 15 mins
                time_score = 0.03
                reasons.append("Moderate time proximity (<= 15 mins)")
            elif delta_seconds > config.STACK_TIME_DECAY_HOURS * 3600:
                time_score = -0.05
                reasons.append("Extended time gap (> 4 hours)")
        except (ValueError, TypeError):
            pass

    if time_score != 0.0:
        breakdown[EvidenceTier.TIME_PROXIMITY.value] = time_score

    # Compute final score
    total = sum(breakdown.values())
    total = max(0.0, min(total, 1.0))

    return CandidateMatchScore(
        stack_id=stack.stack_id,
        total_score=round(total, 4),
        breakdown=breakdown,
        reasons=reasons,
        is_conflicting_bond=False,
    )


def _stack_has_bond_terms_and_quote(stack: DealStack) -> bool:
    has_bond_identity = bool(
        stack.terms.isin
        or stack.terms.instrument
        or stack.terms.issuer
    )
    has_quote = (
        stack.terms.price is not None
        or stack.terms.yield_value is not None
        or bool(stack.terms.price_history)
        or bool(stack.terms.yield_history)
    )
    return has_bond_identity and has_quote


def _stack_participants(stack: DealStack) -> Set[str]:
    return set(stack.terms.counterparties) | {
        message.sender for message in stack.messages if message.sender
    }


def _stack_has_identity(features: MessageBondFeatures) -> bool:
    return bool(
        features.isin
        or (
            (features.instrument or features.issuer)
            and (features.maturity or features.tenor or features.credit_rating)
        )
    )


def _party_route_no_bond_name(
    features: MessageBondFeatures,
    active_stacks: Sequence[DealStack],
) -> Optional[StackAssignmentResult]:
    if _stack_has_identity(features):
        return None
    if re.search(r"\b[A-Za-z]{2}[A-Za-z0-9]{9}\d\b", features.message_text):
        return None

    candidates = []
    for stack in active_stacks:
        conflict, _ = _check_hard_conflicts(features, stack)
        if not conflict:
            candidates.append(stack)
    if not candidates:
        return None

    sender = (features.sender or "").strip()
    party_candidates = [
        stack for stack in candidates
        if sender and sender in _stack_participants(stack)
    ]
    if len(party_candidates) == 1:
        stack = party_candidates[0]
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.ASSIGN_EXISTING,
            assigned_stack_id=stack.stack_id,
            confidence_score=0.90,
            assignment_reason="Reply has no bond name; sender is a party of exactly one active stack",
            candidate_matches=[
                CandidateMatchScore(
                    stack_id=stack.stack_id,
                    total_score=0.90,
                    reasons=["Sender is a known party"],
                )
            ],
            extracted_features=features,
        )

    if len(party_candidates) > 1:
        latest_other = []
        for stack in party_candidates:
            other_messages = [
                message for message in stack.messages
                if message.sender != sender
            ]
            if other_messages:
                latest = max(
                    other_messages,
                    key=lambda message: message.timestamp,
                )
                latest_other.append((latest.timestamp, stack))
        if latest_other:
            latest_timestamp = max(timestamp for timestamp, _ in latest_other)
            latest_stacks = [
                stack for timestamp, stack in latest_other
                if timestamp == latest_timestamp
            ]
            if len(latest_stacks) == 1:
                stack = latest_stacks[0]
                return StackAssignmentResult(
                    message_id=features.message_id,
                    decision=AssignmentDecision.ASSIGN_EXISTING,
                    assigned_stack_id=stack.stack_id,
                    confidence_score=0.85,
                    assignment_reason="Reply has no bond name; latest message in party candidates is from the other party",
                    candidate_matches=[
                        CandidateMatchScore(
                            stack_id=stack.stack_id,
                            total_score=0.85,
                            reasons=["Latest message from the other party"],
                        )
                    ],
                    extracted_features=features,
                )
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.UNRESOLVED,
            confidence_score=0.0,
            assignment_reason="Sender is a party of multiple active stacks and the tie remains unresolved",
            candidate_matches=[
                CandidateMatchScore(stack_id=stack.stack_id, total_score=0.0, reasons=["Party match"])
                for stack in party_candidates
            ],
            requires_human_review=True,
            extracted_features=features,
        )

    quote_candidates = []
    for stack in candidates:
        quote_author = None
        latest_quote = None
        for message in stack.messages:
            quote_features = extract_bond_features({
                "message_id": message.message_id,
                "sender": message.sender,
                "message_text": message.message_text,
                "timestamp": message.timestamp,
            })
            if quote_features.price is not None or quote_features.yield_value is not None:
                latest_quote = message
                quote_author = message.sender
        if quote_author and quote_author != sender:
            quote_candidates.append((latest_quote.timestamp if latest_quote else "", stack))

    if len(quote_candidates) == 1:
        _, stack = quote_candidates[0]
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.ASSIGN_EXISTING,
            assigned_stack_id=stack.stack_id,
            confidence_score=0.80,
            assignment_reason="Sender is party of none; exactly one active stack has an open quote from another party",
            candidate_matches=[
                CandidateMatchScore(
                    stack_id=stack.stack_id,
                    total_score=0.80,
                    reasons=["Unique open quote from another party"],
                )
            ],
            extracted_features=features,
        )
    if len(quote_candidates) > 1:
        if sender.casefold().startswith("unknown"):
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.UNRESOLVED,
                confidence_score=0.0,
                assignment_reason="Unknown sender cannot be matched uniquely between multiple open quotes",
                candidate_matches=[
                    CandidateMatchScore(
                        stack_id=stack.stack_id,
                        total_score=0.0,
                        reasons=["Unknown sender; multiple open quotes"],
                    )
                    for _, stack in quote_candidates
                ],
                requires_human_review=True,
                extracted_features=features,
            )
        latest_timestamp = max(timestamp for timestamp, _ in quote_candidates)
        latest_stacks = [
            stack for timestamp, stack in quote_candidates
            if timestamp == latest_timestamp
        ]
        if len(latest_stacks) == 1:
            stack = latest_stacks[0]
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.ASSIGN_EXISTING,
                assigned_stack_id=stack.stack_id,
                confidence_score=0.75,
                assignment_reason="Sender is party of none; assigned to the stack with the latest open quote",
                candidate_matches=[
                    CandidateMatchScore(
                        stack_id=stack.stack_id,
                        total_score=0.75,
                        reasons=["Latest open quote"],
                    )
                ],
                extracted_features=features,
            )
    return None


def is_bare_acknowledgement_confirmation(
    features: MessageBondFeatures,
    stack: DealStack,
) -> bool:
    has_bond_identity = bool(
        stack.terms.isin or stack.terms.instrument or stack.terms.issuer
    )
    has_quote = (
        stack.terms.price is not None
        or stack.terms.yield_value is not None
        or bool(stack.terms.price_history)
        or bool(stack.terms.yield_history)
    )
    if not has_bond_identity or not has_quote or not features.sender:
        return False

    quote_messages = []
    for message in stack.messages:
        if message.message_id == features.message_id:
            continue
        message_features = extract_bond_features({
            "message_id": message.message_id,
            "sender": message.sender,
            "message_text": message.message_text,
            "timestamp": message.timestamp,
        })
        if message_features.price is not None or message_features.yield_value is not None:
            quote_messages.append(message)
        if (
            message.sender != features.sender
            and re.search(r"\bdone\s+at\s+\d+(?:\.\d+)?\b", message.message_text, re.I)
        ):
            return True

    if not quote_messages:
        return False
    last_quote = max(quote_messages, key=lambda message: message.timestamp)
    return last_quote.sender != features.sender


def _stack_activity_gap_seconds(
    message_timestamp: Optional[str],
    stack: DealStack,
) -> Optional[float]:
    if not message_timestamp or not stack.last_activity_at:
        return None

    try:
        message_time = datetime.fromisoformat(message_timestamp.replace("Z", "+00:00"))
        stack_time = datetime.fromisoformat(stack.last_activity_at.replace("Z", "+00:00"))
        if message_time.tzinfo is None:
            message_time = message_time.replace(tzinfo=timezone.utc)
        else:
            message_time = message_time.astimezone(timezone.utc)
        if stack_time.tzinfo is None:
            stack_time = stack_time.replace(tzinfo=timezone.utc)
        else:
            stack_time = stack_time.astimezone(timezone.utc)
        return (message_time - stack_time).total_seconds()
    except (ValueError, TypeError):
        return None


def _active_acknowledgement_candidates(
    features: MessageBondFeatures,
    active_stacks: Sequence[DealStack],
) -> List[DealStack]:
    candidates = []
    for stack in active_stacks:
        is_conflict, _ = _check_hard_conflicts(features, stack)
        participants = _stack_participants(stack)
        quote_messages = []
        for stack_message in stack.messages:
            quote_features = extract_bond_features({
                "message_id": stack_message.message_id,
                "sender": stack_message.sender,
                "message_text": stack_message.message_text,
                "timestamp": stack_message.timestamp,
            })
            if quote_features.price is not None or quote_features.yield_value is not None:
                quote_messages.append(stack_message)
        last_quote_sender = (
            max(quote_messages, key=lambda message: message.timestamp).sender
            if quote_messages
            else None
        )

        if (
            stack.stack_state == StackState.ACTIVE
            and _stack_has_bond_terms_and_quote(stack)
            and not is_conflict
            and features.sender
            and (
                features.sender in participants
                or features.sender != last_quote_sender
            )
        ):
            candidates.append(stack)
    return candidates


# --------------------------------------------------------------------------
# 5. ORCHESTRATION & ASSIGNMENT LOGIC
# --------------------------------------------------------------------------

def _is_opening_negotiation_message(features: MessageBondFeatures) -> bool:
    """Return True only when a message opens a new trade negotiation rather than confirming/recapping."""
    if features.action not in ("BUY", "SELL", "TWO_WAY", "INQUIRY"):
        return False
    if _CONFIRMATION_RE.search(features.message_text) and not re.search(
        r"\b(?:another|new\s+deal|fresh|also\s+looking)\b",
        features.message_text,
        re.I,
    ):
        return False
    return bool(features.isin or features.instrument or features.issuer)


def _match_recent_sealed_stack(
    features: MessageBondFeatures,
    historical_stacks: Sequence[DealStack],
    assigned_at: str,
) -> Optional[StackAssignmentResult]:
    """
    Associate post-conclusion confirmations, attribute verifications, and operational
    follow-ups back to a recently concluded canonical stack instead of spawning a
    duplicate deal stack or leaving messages unassigned.
    """
    if not historical_stacks or not features.sender:
        return None

    time_window_seconds = config.STACK_POST_SEAL_MINUTES * 60
    has_followup_cue = bool(_POST_SEAL_FOLLOWUP_RE.search(features.message_text))
    has_confirmation_cue = bool(_CONFIRMATION_RE.search(features.message_text)) and "?" not in features.message_text
    has_detail_payload = bool(
        features.explicit_buyer
        or features.explicit_seller
        or features.settlement is not None
        or features.settlement_date is not None
        or features.maturity is not None
        or features.coupon_rate is not None
        or features.price is not None
        or features.yield_value is not None
        or features.credit_rating is not None
        or features.isin is not None
        or has_followup_cue
        or has_confirmation_cue
    )
    if not has_detail_payload:
        return None
    if _is_opening_negotiation_message(features):
        return None

    candidates: List[Tuple[float, DealStack, List[str]]] = []
    for stack in historical_stacks:
        if stack.status != StackStatus.CONCLUDED:
            continue
        gap = _stack_activity_gap_seconds(features.timestamp, stack)
        if gap is None or not (0 <= gap <= time_window_seconds):
            continue
        participants = _stack_participants(stack)
        if features.sender not in participants:
            continue
        is_conflict, _ = _check_hard_conflicts(features, stack)
        if is_conflict:
            continue
        if (
            features.quantity is not None
            and stack.terms.quantity is not None
            and not quantities_match(
                features.quantity,
                features.quantity_unit,
                stack.terms.quantity,
                stack.terms.quantity_unit,
            )
        ):
            continue

        reasons = ["Existing counterparty continuing recently concluded deal"]
        if has_confirmation_cue and features.yield_value is not None and stack.terms.yield_value is not None:
            if abs(features.yield_value - stack.terms.yield_value) <= 0.0001:
                reasons.append("Confirmation recap matches concluded rate")
            else:
                continue
        elif features.price is not None and stack.terms.price is not None:
            if abs(features.price - stack.terms.price) > 0.0001:
                continue
        elif (
            features.price is not None
            and stack.terms.price is None
            and stack.terms.yield_value is not None
            and abs(features.price - stack.terms.yield_value) <= 0.0001
        ):
            reasons.append("Explicit price clarifies concluded rate")

        if has_followup_cue:
            reasons.append("Post-conclusion field/workflow follow-up")
        candidates.append((gap, stack, reasons))

    if not candidates:
        return None

    min_gap = min(gap for gap, _, _ in candidates)
    nearest = [(stack, reasons) for gap, stack, reasons in candidates if abs(gap - min_gap) <= 60.0]
    if len(nearest) == 1:
        stack, reasons = nearest[0]
        logger.info(
            "Assigned post-conclusion message %s (%s) to canonical sealed stack %s: %s",
            features.message_id,
            features.sender,
            stack.stack_id,
            "; ".join(reasons),
        )
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.ASSIGN_EXISTING,
            assigned_stack_id=stack.stack_id,
            confidence_score=0.92,
            assignment_reason="; ".join(reasons),
            candidate_matches=[
                CandidateMatchScore(
                    stack_id=stack.stack_id,
                    total_score=0.92,
                    reasons=reasons,
                )
            ],
            requires_human_review=False,
            assigned_at=assigned_at,
            extracted_features=features,
        )
    return None


def match_message_to_stacks(
    message: Mapping[str, Any] | MessageBondFeatures,
    active_stacks: Sequence[DealStack],
    historical_stacks: Sequence[DealStack] = (),
) -> StackAssignmentResult:
    """
    Deterministically assign an incoming message to an existing active stack,
    designate it as initiating a new stack, or mark it unresolved for human review.
    """
    if isinstance(message, MessageBondFeatures):
        features = message
    else:
        features = extract_bond_features(message)

    assigned_at = datetime.now().isoformat()

    # Explicit reply links remain the strongest evidence, so resolve them first.
    if features.reply_to_message_id:
        for stack in active_stacks:
            if features.reply_to_message_id in {m.message_id for m in stack.messages}:
                is_conflict, _ = _check_hard_conflicts(features, stack)
                if not is_conflict:
                    return StackAssignmentResult(
                        message_id=features.message_id,
                        decision=AssignmentDecision.ASSIGN_EXISTING,
                        assigned_stack_id=stack.stack_id,
                        confidence_score=1.0,
                        assignment_reason=f"Explicit reply to message {features.reply_to_message_id} in active stack",
                        candidate_matches=[CandidateMatchScore(
                            stack_id=stack.stack_id,
                            total_score=1.0,
                            breakdown={EvidenceTier.REPLY_TO.value: 1.0},
                            reasons=["Direct reply match"],
                        )],
                        assigned_at=assigned_at,
                        extracted_features=features,
                    )

        # Reply to Historical (Sealed) Stack Message
        for stack in historical_stacks:
            if features.reply_to_message_id in {m.message_id for m in stack.messages}:
                is_conflict, _ = _check_hard_conflicts(features, stack)
                if not is_conflict:
                    return StackAssignmentResult(
                        message_id=features.message_id,
                        decision=AssignmentDecision.ASSIGN_EXISTING,
                        assigned_stack_id=stack.stack_id,
                        confidence_score=0.95,
                        assignment_reason=f"Explicit reply to historical stack {stack.stack_id}",
                        candidate_matches=[CandidateMatchScore(
                            stack_id=stack.stack_id,
                            total_score=0.95,
                            breakdown={EvidenceTier.REPLY_TO.value: 0.95},
                            reasons=["Direct historical reply match"],
                        )],
                        assigned_at=assigned_at,
                        extracted_features=features,
                    )

    # 1. Noise Exclusion
    if features.is_noise and not features.reply_to_message_id:
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.NOISE_EXCLUDED,
            confidence_score=1.0,
            assignment_reason="Chit-chat or non-trade greeting without trade reference",
            assigned_at=assigned_at,
            extracted_features=features,
        )

    party_route = _party_route_no_bond_name(features, active_stacks)
    if party_route is not None:
        return party_route

    if is_bare_acknowledgement(features.message_text):
        active_ack_candidates = _active_acknowledgement_candidates(
            features,
            active_stacks,
        )
        confirming_active_stacks = [
            stack for stack in active_ack_candidates
            if is_bare_acknowledgement_confirmation(features, stack)
        ]
        if len(confirming_active_stacks) == 1:
            stack = confirming_active_stacks[0]
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.ASSIGN_EXISTING,
                assigned_stack_id=stack.stack_id,
                confidence_score=0.90,
                assignment_reason="Counterparty acknowledgement confirms a quoted active deal stack",
                candidate_matches=[CandidateMatchScore(
                    stack_id=stack.stack_id,
                    total_score=0.90,
                    reasons=["Acknowledgement follows the other party's quote"],
                )],
                assigned_at=assigned_at,
                extracted_features=features,
            )
        if len(confirming_active_stacks) > 1:
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.UNRESOLVED,
                confidence_score=0.0,
                assignment_reason="Bare acknowledgement could confirm multiple active quoted stacks",
                candidate_matches=[
                    CandidateMatchScore(
                        stack_id=stack.stack_id,
                        total_score=0.0,
                        reasons=["Counterparty acknowledgement follows a quote"],
                    )
                    for stack in confirming_active_stacks
                ],
                requires_human_review=True,
                assigned_at=assigned_at,
                extracted_features=features,
            )

        recent_sealed: List[Tuple[float, DealStack]] = []
        time_window_seconds = config.STACK_POST_SEAL_MINUTES * 60
        for stack in historical_stacks:
            gap = _stack_activity_gap_seconds(features.timestamp, stack)
            is_conflict, _ = _check_hard_conflicts(features, stack)
            if (
                gap is not None
                and 0 <= gap <= time_window_seconds
                and features.sender in _stack_participants(stack)
                and not is_conflict
            ):
                recent_sealed.append((gap, stack))

        if recent_sealed:
            nearest_gap = min(gap for gap, _ in recent_sealed)
            nearest_stacks = [
                stack for gap, stack in recent_sealed
                if abs(gap - nearest_gap) < 0.001
            ]
            if len(nearest_stacks) == 1:
                stack = nearest_stacks[0]
                return StackAssignmentResult(
                    message_id=features.message_id,
                    decision=AssignmentDecision.ASSIGN_EXISTING,
                    assigned_stack_id=stack.stack_id,
                    confidence_score=0.95,
                    assignment_reason="Bare acknowledgement follows a recent sealed stack",
                    candidate_matches=[CandidateMatchScore(
                        stack_id=stack.stack_id,
                        total_score=0.95,
                        reasons=["Known party and recent sealed-stack activity"],
                    )],
                    assigned_at=assigned_at,
                    extracted_features=features,
                )
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.UNRESOLVED,
                confidence_score=0.0,
                assignment_reason="Bare acknowledgement matches multiple equally recent sealed stacks",
                candidate_matches=[
                    CandidateMatchScore(
                        stack_id=stack.stack_id,
                        total_score=0.0,
                        reasons=["Recent sealed stack"],
                    )
                    for stack in nearest_stacks
                ],
                requires_human_review=True,
                assigned_at=assigned_at,
                extracted_features=features,
            )

        if len(active_ack_candidates) == 1:
            stack = active_ack_candidates[0]
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.ASSIGN_EXISTING,
                assigned_stack_id=stack.stack_id,
                confidence_score=0.90,
                assignment_reason="Unconfirmed bare acknowledgement matches a quoted active deal stack",
                candidate_matches=[CandidateMatchScore(
                    stack_id=stack.stack_id,
                    total_score=0.90,
                    reasons=["Active stack has bond identity and a quoted level"],
                )],
                assigned_at=assigned_at,
                extracted_features=features,
            )
        if len(active_ack_candidates) > 1:
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.UNRESOLVED,
                confidence_score=0.0,
                assignment_reason="Bare acknowledgement could refer to multiple active quoted stacks",
                candidate_matches=[
                    CandidateMatchScore(
                        stack_id=stack.stack_id,
                        total_score=0.0,
                        reasons=["Active quoted stack"],
                    )
                    for stack in active_ack_candidates
                ],
                requires_human_review=True,
                assigned_at=assigned_at,
                extracted_features=features,
            )

    candidate_scores: List[CandidateMatchScore] = []
    for stack in active_stacks:
        score = score_stack_candidate(features, stack)
        candidate_scores.append(score)

    # Filter out hard conflicts
    valid_candidates = [c for c in candidate_scores if not c.is_conflicting_bond]
    valid_candidates.sort(key=lambda c: c.total_score, reverse=True)

    # 4. Check for New Negotiation Evidence
    # Does the message have sufficient evidence of initiating a distinct negotiation?
    is_opening_quote = bool(
        features.action in ("BUY", "SELL", "TWO_WAY", "INQUIRY")
        and (features.isin or features.instrument or features.issuer)
        and (features.quantity or features.maturity or features.coupon_rate or features.yield_value or features.tenor or features.credit_rating)
    ) or bool(
        features.has_bond_terms
        and (
            features.isin
            or ((features.instrument or features.issuer) and (features.maturity or features.tenor))
            or (features.issuer and features.credit_rating)
        )
    )
    if (
        not is_opening_quote
        and features.isin
        and features.quantity is not None
        and (features.yield_value is not None or features.price is not None)
    ):
        is_opening_quote = True
    if (
        not is_opening_quote
        and re.search(r"\b[A-Za-z]{2}[A-Za-z0-9]{9}\d\b", features.message_text)
        and features.quantity is not None
        and (features.yield_value is not None or features.price is not None)
    ):
        is_opening_quote = True

    # Case A: No active stacks in chat, check post-conclusion sealed stacks before opening a duplicate stack
    if not active_stacks:
        sealed_match = _match_recent_sealed_stack(features, historical_stacks, assigned_at)
        if sealed_match is not None:
            return sealed_match
        if is_opening_quote:
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.NEW_STACK,
                confidence_score=0.90,
                assignment_reason="Initial bond negotiation opened in chat",
                candidate_matches=candidate_scores,
                assigned_at=assigned_at,
                extracted_features=features,
            )
        # Message with partial info but no active stacks
        if features.yield_value is not None or features.quantity is not None:
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.UNRESOLVED,
                confidence_score=0.30,
                assignment_reason="Financial terms present but insufficient bond identity to open a stack",
                candidate_matches=candidate_scores,
                requires_human_review=True,
                assigned_at=assigned_at,
                extracted_features=features,
            )
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.NOISE_EXCLUDED,
            confidence_score=0.90,
            assignment_reason="Message lacks bond negotiation terms",
            candidate_matches=candidate_scores,
            assigned_at=assigned_at,
            extracted_features=features,
        )

    # Case B: All active stacks conflict with this message's bond identity
    if active_stacks and not valid_candidates:
        sealed_match = _match_recent_sealed_stack(features, historical_stacks, assigned_at)
        if sealed_match is not None:
            return sealed_match
        if is_opening_quote:
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.NEW_STACK,
                confidence_score=0.95,
                assignment_reason="Distinct bond identity conflicts with all active stacks; new negotiation started",
                candidate_matches=candidate_scores,
                assigned_at=assigned_at,
                extracted_features=features,
            )
        # Conflicted but lacks enough info to start its own stack
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.UNRESOLVED,
            confidence_score=0.20,
            assignment_reason="Message conflicts with existing active stacks but lacks full bond identity",
            candidate_matches=candidate_scores,
            requires_human_review=True,
            assigned_at=assigned_at,
            extracted_features=features,
        )

    top_candidate = valid_candidates[0]

    # Case C: Same ISIN/Bond but independent negotiation from an external counterparty
    # If the message is a fresh opening quote/offer from an external party without reply linkage
    if is_opening_quote and not features.reply_to_message_id:
        top_stack = next(s for s in active_stacks if s.stack_id == top_candidate.stack_id)
        existing_parties = set(top_stack.terms.counterparties) | {m.sender for m in top_stack.messages if m.sender}
        if features.sender and features.sender not in existing_parties and len(existing_parties) >= 2:
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.NEW_STACK,
                confidence_score=0.90,
                assignment_reason="Independent negotiation for bond from external counterparty",
                candidate_matches=candidate_scores,
                assigned_at=assigned_at,
                extracted_features=features,
            )

    trade_signal = bool(
        features.price is not None
        or features.yield_value is not None
        or features.quantity is not None
        or features.settlement is not None
        or features.settlement_date is not None
        or features.maturity is not None
        or features.coupon_rate is not None
        or features.credit_rating is not None
        or features.explicit_buyer is not None
        or features.explicit_seller is not None
        or features.action in ("BUY", "SELL", "TWO_WAY", "INQUIRY")
    )
    if len(active_stacks) == 1 and trade_signal and features.sender:
        only_stack = active_stacks[0]
        activity_gap = _stack_activity_gap_seconds(features.timestamp, only_stack)
        if (
            not top_candidate.is_conflicting_bond
            and activity_gap is not None
            and 0 <= activity_gap <= config.STACK_TIME_DECAY_HOURS * 3600
        ):
            negotiation_tier = EvidenceTier.NEGOTIATION_CONTINUITY.value
            if negotiation_tier not in top_candidate.breakdown:
                top_candidate.breakdown[negotiation_tier] = 0.20
                top_candidate.reasons.append(
                    "Single-active-stack contextual trade continuation (+0.20)"
                )
                top_candidate.total_score = round(
                    max(0.0, min(sum(top_candidate.breakdown.values()), 1.0)),
                    4,
                )

            score_contributions = ", ".join(
                f"{evidence}={score:.2f}"
                for evidence, score in top_candidate.breakdown.items()
            )
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.ASSIGN_EXISTING,
                assigned_stack_id=only_stack.stack_id,
                confidence_score=top_candidate.total_score,
                assignment_reason=(
                    "Contextual continuation in single active stack "
                    f"(score={top_candidate.total_score:.2f}; {score_contributions}): "
                    f"{'; '.join(top_candidate.reasons)}"
                ),
                candidate_matches=candidate_scores,
                requires_human_review=False,
                assigned_at=assigned_at,
                extracted_features=features,
            )

    # 5. Check High-Confidence Match
    if top_candidate.total_score >= config.STACK_HIGH_CONFIDENCE_THRESHOLD:
        # Check Ambiguity with second candidate
        if len(valid_candidates) > 1:
            second_candidate = valid_candidates[1]
            if second_candidate.total_score >= config.STACK_NEW_NEGOTIATION_THRESHOLD:
                delta = top_candidate.total_score - second_candidate.total_score
                if delta < config.STACK_AMBIGUITY_DELTA_THRESHOLD:
                    return StackAssignmentResult(
                        message_id=features.message_id,
                        decision=AssignmentDecision.UNRESOLVED,
                        confidence_score=top_candidate.total_score,
                        assignment_reason=(
                            f"Ambiguous match between stack {top_candidate.stack_id} ({top_candidate.total_score:.2f}) "
                            f"and stack {second_candidate.stack_id} ({second_candidate.total_score:.2f}) "
                            f"[delta {delta:.2f} < {config.STACK_AMBIGUITY_DELTA_THRESHOLD}]"
                        ),
                        candidate_matches=candidate_scores,
                        requires_human_review=True,
                        assigned_at=assigned_at,
                        extracted_features=features,
                    )

        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.ASSIGN_EXISTING,
            assigned_stack_id=top_candidate.stack_id,
            confidence_score=top_candidate.total_score,
            assignment_reason=f"High-confidence match: {'; '.join(top_candidate.reasons[:3])}",
            candidate_matches=candidate_scores,
            requires_human_review=False,
            assigned_at=assigned_at,
            extracted_features=features,
        )

    # 6. Moderate Confidence Match (between NEW_NEGOTIATION and HIGH_CONFIDENCE)
    if top_candidate.total_score >= config.STACK_NEW_NEGOTIATION_THRESHOLD:
        # If there's an ambiguity with a close runner-up
        if len(valid_candidates) > 1:
            second_candidate = valid_candidates[1]
            if (top_candidate.total_score - second_candidate.total_score) < config.STACK_AMBIGUITY_DELTA_THRESHOLD:
                return StackAssignmentResult(
                    message_id=features.message_id,
                    decision=AssignmentDecision.UNRESOLVED,
                    confidence_score=top_candidate.total_score,
                    assignment_reason="Multiple active stacks match with similar moderate scores",
                    candidate_matches=candidate_scores,
                    requires_human_review=True,
                    assigned_at=assigned_at,
                    extracted_features=features,
                )

        # In a single-stack context, a clear continuation or counterparty update
        if len(valid_candidates) == 1 and (
            len(active_stacks) == 1
            or (features.sender and features.sender in _stack_participants(
                next(s for s in active_stacks if s.stack_id == top_candidate.stack_id)
            ))
        ) and (
            EvidenceTier.NEGOTIATION_CONTINUITY.value in top_candidate.breakdown
            or EvidenceTier.COUNTERPARTY_CONTINUITY.value in top_candidate.breakdown
            or EvidenceTier.TERMS_CONTINUITY.value in top_candidate.breakdown
        ):
            logger.info(
                "Resolved single non-conflicting candidate %s for message %s (score=%.2f)",
                top_candidate.stack_id,
                features.message_id,
                top_candidate.total_score,
            )
            label = (
                "single active stack"
                if len(active_stacks) == 1
                else "single candidate stack"
            )
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.ASSIGN_EXISTING,
                assigned_stack_id=top_candidate.stack_id,
                confidence_score=top_candidate.total_score,
                assignment_reason=f"Contextual continuation in {label}: {'; '.join(top_candidate.reasons)}",
                candidate_matches=candidate_scores,
                requires_human_review=False,
                assigned_at=assigned_at,
                extracted_features=features,
            )

        # Ambiguous acknowledgment ("ok", "done") without sufficient single-stack confidence
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.UNRESOLVED,
            confidence_score=top_candidate.total_score,
            assignment_reason="Moderate match score requires human verification",
            candidate_matches=candidate_scores,
            requires_human_review=True,
            assigned_at=assigned_at,
            extracted_features=features,
        )

    # 7. Low Score Fallback
    if is_opening_quote:
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.NEW_STACK,
            confidence_score=0.80,
            assignment_reason="Independent quote creates a new deal stack",
            candidate_matches=candidate_scores,
            assigned_at=assigned_at,
            extracted_features=features,
        )

    # If it has some financial or agreement cues, do not silently discard
    raw_lower = features.message_text.casefold().strip()
    if (
        _CONFIRMATION_RE.search(raw_lower)
        or _COUNTEROFFER_RE.search(raw_lower)
        or features.yield_value is not None
        or features.quantity is not None
        or features.settlement is not None
        or features.lifecycle_event_type in (
            "TRADE_ON_HOLD",
            "AWAITING_CONFIRMATION",
            "TRADE_CORRECTED",
            "TRADE_REJECTED",
            "TRADE_CANCELLED",
        )
    ):
        return StackAssignmentResult(
            message_id=features.message_id,
            decision=AssignmentDecision.UNRESOLVED,
            confidence_score=top_candidate.total_score if valid_candidates else 0.0,
            assignment_reason="Unassigned message with negotiation signals flagged for review",
            candidate_matches=candidate_scores,
            requires_human_review=True,
            assigned_at=assigned_at,
            extracted_features=features,
        )

    return StackAssignmentResult(
        message_id=features.message_id,
        decision=AssignmentDecision.NOISE_EXCLUDED,
        confidence_score=0.85,
        assignment_reason="Message lacks sufficient trade relevance to assign or open a stack",
        candidate_matches=candidate_scores,
        assigned_at=assigned_at,
        extracted_features=features,
    )