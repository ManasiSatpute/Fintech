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

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import config
from deal_stack_models import (
    AssignmentDecision,
    CandidateMatchScore,
    DealStack,
    DealTerms,
    EvidenceTier,
    MessageBondFeatures,
    StackAssignmentResult,
    StackStatus,
)
from isin_utils import extract_isin_from_message
from lifecycle import classify_message_lifecycle_event
from normalize import normalize_quantity, normalize_yield_coupon, resolve_settlement


# --------------------------------------------------------------------------
# 1. COMPILED REGEX PATTERNS FOR FEATURE EXTRACTION
# --------------------------------------------------------------------------

_CHITCHAT_PATTERNS = [
    re.compile(r"^\s*(?:hi|hello|hey|gm|gn|good\s+(?:morning|afternoon|evening|night))\s*[!.]*\s*$", re.I),
    re.compile(r"^\s*(?:thanks|thank\s+you|thx|ty|welcome|you['\s]?re\s+welcome)\s*[!.]*\s*$", re.I),
    re.compile(r"^\s*(?:bye|goodbye|cya|take\s+care|tc|have\s+a\s+good\s+day)\s*[!.]*\s*$", re.I),
    re.compile(r"^\s*(?:how\s+are\s+you|kaisa\s+hai|sab\s+theek|all\s+good)\s*[?!.]*\s*$", re.I),
    re.compile(r"^\s*(?:happy\s+(?:diwali|new\s+year|holi|weekend))\s*[!.]*\s*$", re.I),
]

_INSTRUMENT_PATTERNS = [
    (re.compile(r"\b(?:SDL|State\s+Development\s+Loans?)\b", re.I), "SDL"),
    (re.compile(r"\b(?:GS|G-Sec|Gsec|Government\s+Securit(?:y|ies)|GoI)\b", re.I), "GS"),
    (re.compile(r"\b(?:TBILL|T-Bills?|Treasury\s+Bills?)\b", re.I), "TBILL"),
    (re.compile(r"\b(?:NCD|NCDs|Non\s+Convertible\s+Debentures?)\b", re.I), "NCD"),
]

_COMMON_ISSUERS = [
    "Oxyzo", "Sammaan", "Samman", "Muthoot", "Vedika", "Hinduja Leyland",
    "Indostar", "Kosamattam", "LIC Housing", "Arka", "NHAI", "HUDCO",
    "PFC", "REC", "NABARD", "IRFC", "HDFC", "SBI", "ICICI", "KIIFB",
    "Meghalaya Energy", "Tata Capital", "Bajaj Finance", "L&T", "Reliance",
]
_ISSUER_REGEXES = [
    (re.compile(rf"\b{re.escape(name)}\b", re.I), name)
    for name in _COMMON_ISSUERS
]

_MATURITY_YEAR_RE = re.compile(
    r"\b(?:(?:maturing|maturity|tenor|due)?\s*(?:in|on)?\s*)?"
    r"(?P<year>20[2-5][0-9])\b",
    re.I,
)

_COUPON_IN_NAME_RE = re.compile(
    r"\b(?P<rate>\d{1,2}(?:\.\d{1,4})?)\s*%\s*(?P<name>[A-Za-z0-9\-]+)",
    re.I,
)

_IMPLICIT_COUPON_RE = re.compile(
    r"\b(?P<rate>\d{1,2}\.\d{1,4})\s+(?P<inst>SDL|GS|G-Sec|Gsec|NCD)\b",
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
    r"\b(?:done|deal\s+done|trade\s+done|done\s+deal|confirmed|deal\s+confirmed|"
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

_ISSUER_INDUSTRY_MAP: Dict[str, str] = {
    # NBFC / Financial Services
    "Oxyzo": "NBFC",
    "Sammaan": "NBFC",
    "Samman": "NBFC",
    "Muthoot": "NBFC",
    "Vedika": "NBFC",
    "Hinduja Leyland": "NBFC",
    "Indostar": "NBFC",
    "Kosamattam": "NBFC",
    "Arka": "NBFC",
    "Tata Capital": "NBFC",
    "Bajaj Finance": "NBFC",
    "Poonawalla": "NBFC",
    "Shriram": "NBFC",
    "Cholamandalam": "NBFC",

    # Housing Finance (HFC)
    "LIC Housing": "HOUSING_FINANCE",
    "HDFC": "HOUSING_FINANCE",
    "PNB Housing": "HOUSING_FINANCE",
    "Aadhar": "HOUSING_FINANCE",
    "Can Fin": "HOUSING_FINANCE",

    # PSU / Quasi-Government
    "REC": "PSU",
    "PFC": "PSU",
    "IRFC": "PSU",
    "NABARD": "PSU",
    "NHAI": "PSU",
    "HUDCO": "PSU",
    "GAIL": "PSU",
    "IOCL": "PSU",
    "ONGC": "PSU",
    "Power Grid": "PSU",

    # Power & Energy
    "Meghalaya Energy": "POWER",
    "NTPC": "POWER",
    "Adani Green": "POWER",
    "Tata Power": "POWER",
    "NHPC": "POWER",
    "KIIFB": "INFRASTRUCTURE",

    # Banking
    "SBI": "BANKING",
    "ICICI": "BANKING",
    "Axis": "BANKING",
    "Bank of Baroda": "BANKING",
    "PNB": "BANKING",
    "Kotak": "BANKING",

    # Infrastructure / Conglomerates
    "L&T": "INFRASTRUCTURE",
    "Reliance": "CONGLOMERATE",
    "Tata Sons": "CONGLOMERATE",
    "Bharti Airtel": "TELECOM",
}

_EXPLICIT_INDUSTRY_PATTERNS = [
    (re.compile(r"\b(?:NBFC|non\s*banking\s*financial(?:\s*company)?)\b", re.I), "NBFC"),
    (re.compile(r"\b(?:HFC|housing\s*finance(?:\s*company)?)\b", re.I), "HOUSING_FINANCE"),
    (re.compile(r"\b(?:PSU|public\s*sector(?:\s*undertaking)?|quasi\s*gov(?:ernment|t)?)\b", re.I), "PSU"),
    (re.compile(r"\b(?:Power\s*sector|Energy\s*sector|DISCOM)\b", re.I), "POWER"),
    (re.compile(r"\b(?:Bank|Banking|Bank\s*tier\s*2|AT1|Perpetual\s*bond)\b", re.I), "BANKING"),
    (re.compile(r"\b(?:Infra|Infrastructure)\b", re.I), "INFRASTRUCTURE"),
]

_RATING_AGENCY_PREFIX = r"(?:CRISIL|ICRA|CARE|IND(?:\s+RATINGS)?|INDIA\s+RATINGS|BRICKWORK|ACUITE|BWR)"
_RATING_TIERS = r"(?:AAA|AA\+|AA\-|AA|A\+|A\-|A|BBB\+|BBB\-|BBB|A1\+|A1|SOV|SOVEREIGN)"

_CREDIT_RATING_RE = re.compile(
    rf"\b(?:{_RATING_AGENCY_PREFIX}\s+)?(?P<rating>{_RATING_TIERS})(?![A-Za-z0-9+-])(?:\s+(?:rated|rating|paper))?|"
    rf"\b(?:rated|rating)\s*[:=]?\s*(?:{_RATING_AGENCY_PREFIX}\s+)?(?P<rating2>{_RATING_TIERS})(?![A-Za-z0-9+-])|"
    rf"\b(?:{_RATING_AGENCY_PREFIX})\s+(?P<rating3>{_RATING_TIERS})(?![A-Za-z0-9+-])",
    re.I,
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

    # 1. Noise / Chit-Chat Detection
    is_noise = False
    if any(pat.search(raw_text) for pat in _CHITCHAT_PATTERNS):
        is_noise = True

    # 2. ISIN Extraction via existing isin_utils
    isin_candidate: Optional[str] = None
    if raw_text:
        isin_res = extract_isin_from_message(raw_text, message_id=message_id)
        if isin_res.normalized_identifier:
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

    # 5. Maturity Detection (Year or tenor)
    maturity: Optional[str] = None
    mat_match = _MATURITY_YEAR_RE.search(raw_text)
    if mat_match:
        maturity = mat_match.group("year")

    # 6. Coupon Rate Detection
    coupon_rate: Optional[float] = None
    coupon_in_name = _COUPON_IN_NAME_RE.search(raw_text)
    if coupon_in_name:
        try:
            coupon_rate = float(coupon_in_name.group("rate"))
        except ValueError:
            pass
    if coupon_rate is None:
        implicit_match = _IMPLICIT_COUPON_RE.search(raw_text)
        if implicit_match:
            try:
                coupon_rate = float(implicit_match.group("rate"))
            except ValueError:
                pass

    # 7. Quantity Extraction via existing normalize.py
    quantity: Optional[float] = None
    quantity_unit: Optional[str] = None
    qty_res = normalize_quantity(raw_text)
    if qty_res and qty_res.get("value") is not None:
        val = qty_res["value"]
        if isinstance(val, (int, float)):
            quantity = float(val)
        elif isinstance(val, dict) and "min" in val:
            quantity = float(val["min"])
        quantity_unit = qty_res.get("unit")

    # 8. Yield / Rate / Two-Way Quotes via normalize.py
    yield_value: Optional[float] = None
    price_value: Optional[float] = None
    yc_res = normalize_yield_coupon(raw_text)
    if yc_res.get("yields"):
        # Take the primary explicit yield quote
        yield_value = float(yc_res["yields"][-1])
    elif yc_res.get("two_way_quotes"):
        yield_value = float(yc_res["two_way_quotes"][0]["values"][0])

    if yield_value is None:
        # Check yield cues with optional connector (e.g. "offer level is 7.25", "level 7.25", "at 7.25", "7.25 done")
        cued_yield_match = re.search(
            r"\b(?:bid|offer|lvl|level|yield|ytm|rate|bhav|price|at|@)\s*(?:is|at|:|=)?\s*(\d{1,2}\.\d{1,4})\b",
            raw_text,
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
            raw_text,
            re.I,
        )
        if standalone_match:
            try:
                candidate_yield = float(standalone_match.group("val"))
                if 3.0 <= candidate_yield <= 25.0:
                    yield_value = candidate_yield
            except ValueError:
                pass

    # Check for clean price (around 90.0 - 115.0 with price cues or standalone after @)
    price_match = re.search(r"\b(?:price|clean\s+price|at|@)\s*[:=]?\s*(\d{2,3}(?:\.\d{1,4})?)\b", raw_text, re.I)
    if price_match:
        try:
            p_val = float(price_match.group(1))
            if 50.0 <= p_val <= 200.0 and p_val != yield_value:
                price_value = p_val
        except ValueError:
            pass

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
    elif industry is None and instrument:
        if instrument == "SDL":
            industry = "STATE_GOVT"
        elif instrument in ("GS", "TBILL"):
            industry = "CENTRAL_GOVT"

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

    # 9. Action / Trading Intent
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
        or (credit_rating is not None)
        or (tenor is not None)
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
        elif _CONFIRMATION_RE.search(raw_text) and has_bond_terms:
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
        has_bond_terms=has_bond_terms,
        is_noise=is_noise,
        lifecycle_event_type=lifecycle_type,
    )


# --------------------------------------------------------------------------
# 3. FINGERPRINT & CONFLICT DETECTION
# --------------------------------------------------------------------------

def compute_subject_fingerprint(
    features: MessageBondFeatures | DealTerms,
) -> str:
    """
    Generate a normalized, deterministic identity fingerprint for a bond deal.
    """
    if features.isin:
        return f"ISIN:{features.isin.upper()}"

    parts = []
    if features.issuer:
        parts.append(unicodedata.normalize("NFKC", features.issuer).strip().upper())
    if features.instrument:
        parts.append(unicodedata.normalize("NFKC", features.instrument).strip().upper())
    industry = getattr(features, "industry", None)
    if industry:
        parts.append(unicodedata.normalize("NFKC", industry).strip().upper())
    if features.maturity:
        parts.append(str(features.maturity).strip())
    tenor = getattr(features, "tenor", None)
    if tenor:
        parts.append(str(tenor).strip().upper())
    credit_rating = getattr(features, "credit_rating", None)
    if credit_rating:
        parts.append(unicodedata.normalize("NFKC", credit_rating).strip().upper())
    if features.coupon_rate is not None:
        parts.append(f"{features.coupon_rate:g}%")

    if parts:
        return f"BOND:{':'.join(parts)}"
    return "BOND:UNKNOWN"


def _check_hard_conflicts(
    features: MessageBondFeatures,
    stack: DealStack,
) -> Tuple[bool, Optional[str]]:
    """
    Check if a message directly contradicts an active deal stack's identity.
    Rule: A different bond identity is strong evidence of a separate deal.
    """
    # 1. ISIN Conflict
    if features.isin and stack.isin and features.isin != stack.isin:
        return True, f"Differing ISIN: '{features.isin}' vs stack '{stack.isin}'"

    # 2. Instrument Conflict (e.g., SDL vs GS vs TBILL vs NCD)
    if features.instrument and stack.instrument:
        if features.instrument.upper() != stack.instrument.upper():
            return True, f"Differing instrument: '{features.instrument}' vs stack '{stack.instrument}'"

    # 3. Issuer Conflict
    if features.issuer and stack.issuer:
        norm_feat = unicodedata.normalize("NFKC", features.issuer).casefold().strip()
        norm_stack = unicodedata.normalize("NFKC", stack.issuer).casefold().strip()
        if norm_feat != norm_stack:
            return True, f"Differing issuer: '{features.issuer}' vs stack '{stack.issuer}'"

    # 4. Maturity Conflict (e.g., 2027 vs 2028)
    if features.maturity and stack.maturity:
        if str(features.maturity).strip() != str(stack.maturity).strip():
            return True, f"Differing maturity: '{features.maturity}' vs stack '{stack.maturity}'"

    # 5. Coupon Conflict (significant difference on distinct bonds without ISIN match)
    if features.coupon_rate is not None and stack.coupon_rate is not None:
        if abs(features.coupon_rate - stack.coupon_rate) > 0.05:
            # If neither has an ISIN or instruments differ, this is a distinct bond
            if not (features.isin and stack.isin and features.isin == stack.isin):
                return True, f"Differing coupon: {features.coupon_rate}% vs stack {stack.coupon_rate}%"

    # 6. Credit Rating Conflict (e.g., AAA vs AA- / BBB without ISIN match)
    stack_rating = stack.credit_rating or stack.terms.credit_rating
    if features.credit_rating and stack_rating:
        norm_feat_rating = features.credit_rating.strip().upper()
        norm_stack_rating = stack_rating.strip().upper()
        if norm_feat_rating != norm_stack_rating:
            if not (features.isin and stack.isin and features.isin == stack.isin):
                return True, f"Differing credit rating: '{features.credit_rating}' vs stack '{stack_rating}'"

    # 7. Tenor Conflict (e.g., 10Y vs 3Y)
    stack_tenor = stack.tenor or stack.terms.tenor
    if features.tenor and stack_tenor:
        if features.tenor.strip().upper() != stack_tenor.strip().upper():
            try:
                t1 = float(features.tenor.strip().rstrip("Yy"))
                t2 = float(stack_tenor.strip().rstrip("Yy"))
                if abs(t1 - t2) >= 0.5:
                    return True, f"Differing tenor: '{features.tenor}' vs stack '{stack_tenor}'"
            except (ValueError, TypeError):
                if features.tenor.strip().upper() != stack_tenor.strip().upper():
                    return True, f"Differing tenor: '{features.tenor}' vs stack '{stack_tenor}'"

    # 8. Industry Sector Conflict (e.g., PSU vs NBFC without ISIN match)
    stack_industry = stack.industry or stack.terms.industry
    if features.industry and stack_industry:
        if features.industry.upper() != stack_industry.upper():
            if not (features.isin and stack.isin and features.isin == stack.isin):
                return True, f"Differing industry sector: '{features.industry}' vs stack '{stack_industry}'"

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
    if features.instrument and stack.instrument and features.instrument.upper() == stack.instrument.upper():
        inst_issuer_score += 0.20
        reasons.append(f"Instrument match ({features.instrument})")
    elif features.instrument and not stack.instrument:
        inst_issuer_score += 0.05

    if features.issuer and stack.issuer:
        if features.issuer.casefold() == stack.issuer.casefold():
            inst_issuer_score += 0.20
            reasons.append(f"Issuer match ({features.issuer})")
    elif features.issuer and not stack.issuer:
        inst_issuer_score += 0.05

    stack_industry = stack.industry or stack.terms.industry
    if features.industry and stack_industry:
        if features.industry.upper() == stack_industry.upper():
            inst_issuer_score += 0.10
            reasons.append(f"Industry sector match ({features.industry})")
    elif features.industry and not stack_industry:
        inst_issuer_score += 0.03

    if inst_issuer_score > 0:
        breakdown[EvidenceTier.INSTRUMENT_ISSUER.value] = round(min(inst_issuer_score, 0.40), 2)

    # ----------------------------------------------------------------------
    # Tier 4: Maturity, coupon, rating similarity (+0.15 to +0.35)
    # ----------------------------------------------------------------------
    maturity_coupon_score = 0.0
    if features.maturity and stack.maturity and str(features.maturity) == str(stack.maturity):
        maturity_coupon_score += 0.20
        reasons.append(f"Maturity match ({features.maturity})")
    elif features.maturity and not stack.maturity:
        maturity_coupon_score += 0.05

    if features.coupon_rate is not None and stack.coupon_rate is not None:
        if abs(features.coupon_rate - stack.coupon_rate) <= 0.01:
            maturity_coupon_score += 0.15
            reasons.append(f"Coupon match ({features.coupon_rate}%)")
    elif features.coupon_rate is not None and stack.coupon_rate is None:
        maturity_coupon_score += 0.05

    stack_rating = stack.credit_rating or stack.terms.credit_rating
    if features.credit_rating and stack_rating:
        if features.credit_rating.upper() == stack_rating.upper():
            maturity_coupon_score += 0.10
            reasons.append(f"Credit rating match ({features.credit_rating})")
    elif features.credit_rating and not stack_rating:
        maturity_coupon_score += 0.03

    stack_tenor = stack.tenor or stack.terms.tenor
    if features.tenor and stack_tenor:
        if features.tenor.upper() == stack_tenor.upper():
            maturity_coupon_score += 0.15
            reasons.append(f"Tenor match ({features.tenor})")
    elif features.tenor and not stack_tenor:
        maturity_coupon_score += 0.03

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
        if abs(features.quantity - stack.terms.quantity) <= 0.001:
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


# --------------------------------------------------------------------------
# 5. ORCHESTRATION & ASSIGNMENT LOGIC
# --------------------------------------------------------------------------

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

    # 2. Reply to Active Stack Message
    if features.reply_to_message_id:
        for stack in active_stacks:
            if features.reply_to_message_id in {m.message_id for m in stack.messages}:
                is_conflict, conflict_reason = _check_hard_conflicts(features, stack)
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

    # 3. Score all active stacks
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

    # Case A: No active stacks in chat, and message has bond negotiation evidence
    if not active_stacks:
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

        # In a single-stack context, a clear continuation (e.g. price counter, negotiation step)
        if len(active_stacks) == 1 and (
            EvidenceTier.NEGOTIATION_CONTINUITY.value in top_candidate.breakdown
            or EvidenceTier.COUNTERPARTY_CONTINUITY.value in top_candidate.breakdown
            or EvidenceTier.TERMS_CONTINUITY.value in top_candidate.breakdown
        ):
            return StackAssignmentResult(
                message_id=features.message_id,
                decision=AssignmentDecision.ASSIGN_EXISTING,
                assigned_stack_id=top_candidate.stack_id,
                confidence_score=top_candidate.total_score,
                assignment_reason=f"Contextual continuation in single active stack: {'; '.join(top_candidate.reasons)}",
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
