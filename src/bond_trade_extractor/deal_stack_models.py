"""
Deal Stack Models and Enums for Dynamic WhatsApp Bond Trade Deal Stacking.

Defines:
1. Business lifecycle statuses strictly constrained to:
   - PENDING
   - CONCLUDED
   - REJECTED
2. Stack state (ACTIVE, SEALED) and seal reasons.
3. Assignment decisions and evidence tiers for explainable, deterministic matching.
4. Pydantic models for deal terms, stack messages, stack events, candidates, and deal stacks.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------
# 1. LIFECYCLE AND DEAL STACK STATUS ENUMS
# --------------------------------------------------------------------------

class StackStatus(str, Enum):
    """
    Business status of a deal stack.
    The business domain uses strictly three statuses:
    - PENDING: Initial status, negotiation ongoing, inquiry, counteroffer, pending confirmation.
    - CONCLUDED: Deal explicitly confirmed by relevant parties with verifiable message evidence.
    - REJECTED: Offer explicitly declined, cancelled, or abandoned.
    """
    PENDING = "PENDING"
    CONCLUDED = "CONCLUDED"
    REJECTED = "REJECTED"


class StackState(str, Enum):
    """Internal operating state of a deal stack in memory and database."""
    ACTIVE = "ACTIVE"
    SEALED = "SEALED"


class SealReason(str, Enum):
    """
    Formal reason for sealing a deal stack.
    Once sealed, a stack is no longer an active candidate for new conversational messages,
    though replies to its messages may still reference it.
    """
    EXPLICIT_CONCLUSION = "EXPLICIT_CONCLUSION"
    EXPLICIT_REJECTION = "EXPLICIT_REJECTION"
    SUPERSEDED_NEGOTIATION = "SUPERSEDED_NEGOTIATION"
    BATCH_END = "BATCH_END"


class AssignmentDecision(str, Enum):
    """Result of deterministic matching between a message and active deal stacks."""
    ASSIGN_EXISTING = "ASSIGN_EXISTING"   # High-confidence match to an existing active stack
    NEW_STACK = "NEW_STACK"               # Sufficient evidence of a new independent negotiation
    UNRESOLVED = "UNRESOLVED"             # Ambiguous match between multiple stacks or uncertain
    NOISE_EXCLUDED = "NOISE_EXCLUDED"     # Small talk, pure greeting, or non-bond noise


class EvidenceTier(str, Enum):
    """Evidence hierarchy tiers for deterministic message-to-stack matching."""
    REPLY_TO = "reply_to"
    EXACT_ISIN = "exact_isin"
    INSTRUMENT_ISSUER = "instrument_issuer"
    MATURITY_COUPON_RATING = "maturity_coupon_rating"
    COUNTERPARTY_CONTINUITY = "counterparty_continuity"
    NEGOTIATION_CONTINUITY = "negotiation_continuity"
    TERMS_CONTINUITY = "terms_continuity"
    TIME_PROXIMITY = "time_proximity"


# --------------------------------------------------------------------------
# 2. FEATURE EXTRACTION & DEAL TERMS MODELS
# --------------------------------------------------------------------------

class MessageBondFeatures(BaseModel):
    """Deterministic bond features extracted from an individual WhatsApp message."""
    model_config = ConfigDict(extra="ignore")

    message_id: str
    sender: str
    message_text: str
    timestamp: Optional[str] = None
    reply_to_message_id: Optional[str] = None
    reply_to_text: Optional[str] = None
    direction: Optional[str] = None
    is_own: Optional[bool] = None

    # Extracted bond identity markers
    isin: Optional[str] = None
    issuer: Optional[str] = None
    instrument: Optional[str] = None  # e.g., 'SDL', 'GS', 'G-Sec', 'T-Bill', 'NCD'
    industry: Optional[str] = None    # e.g., 'NBFC', 'PSU', 'HOUSING_FINANCE', 'POWER', 'BANKING', 'STATE_GOVT', 'CENTRAL_GOVT', 'INFRASTRUCTURE'
    maturity: Optional[str] = None    # e.g., '2028', '2027', or full date
    tenor: Optional[str] = None       # e.g., '5Y', '10Y', '3Y', '2.5Y'
    coupon_rate: Optional[float] = None
    credit_rating: Optional[str] = None # e.g., 'AAA', 'AA+', 'AA', 'AA-', 'A1+', 'SOV'

    # Extracted financial negotiation terms
    action: Optional[str] = None      # 'BUY', 'SELL', 'TWO_WAY', 'INQUIRY'
    explicit_buyer: Optional[str] = None
    explicit_seller: Optional[str] = None
    quantity: Optional[float] = None
    quantity_unit: Optional[str] = None
    price: Optional[float] = None
    yield_value: Optional[float] = None
    spread: Optional[float] = None    # e.g., 25.0 (for 25 bps)
    spread_raw: Optional[str] = None  # e.g., '+25 bps'
    settlement: Optional[str] = None  # e.g., 'T0', 'T1', 'T2', 'OTHER'
    settlement_date: Optional[str] = None
    settlement_text: Optional[str] = None

    # Classification indicators
    has_bond_terms: bool = False
    is_noise: bool = False
    lifecycle_event_type: Optional[str] = None


class DealTerms(BaseModel):
    """Accumulated financial terms and identity of a bond deal within a stack."""
    model_config = ConfigDict(extra="ignore")

    isin: Optional[str] = None
    issuer: Optional[str] = None
    instrument: Optional[str] = None
    industry: Optional[str] = None
    maturity: Optional[str] = None
    tenor: Optional[str] = None
    coupon_rate: Optional[float] = None
    credit_rating: Optional[str] = None
    action: Optional[str] = None
    quantity: Optional[float] = None
    quantity_unit: Optional[str] = None
    price: Optional[float] = None
    yield_value: Optional[float] = None
    spread: Optional[float] = None
    spread_raw: Optional[str] = None
    settlement: Optional[str] = None
    settlement_date: Optional[str] = None
    settlement_text: Optional[str] = None
    transaction_date: Optional[str] = None
    buyer: Optional[str] = None
    seller: Optional[str] = None
    counterparties: List[str] = Field(default_factory=list)
    subject_fingerprint: str = ""
    field_evidence: Dict[str, List[str]] = Field(default_factory=dict)
    detailed_field_evidence: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    yield_history: List[Dict[str, Any]] = Field(default_factory=list)
    price_history: List[Dict[str, Any]] = Field(default_factory=list)
    quantity_history: List[Dict[str, Any]] = Field(default_factory=list)
    spread_history: List[Dict[str, Any]] = Field(default_factory=list)
    settlement_history: List[Dict[str, Any]] = Field(default_factory=list)
    conflicting_terms: List[Dict[str, Any]] = Field(default_factory=list)
    has_conflicting_terms: bool = False

    def get_missing_fields(self) -> List[str]:
        """Identify missing core transaction fields required for trade execution."""
        missing = []
        if not self.isin and not (self.instrument or self.issuer):
            missing.append("isin_or_instrument")
        if self.quantity is None:
            missing.append("quantity")
        if self.yield_value is None and self.price is None:
            missing.append("price_or_yield")
        if not self.buyer:
            missing.append("buyer")
        if not self.seller:
            missing.append("seller")
        return missing

    def is_tradeable(self) -> bool:
        """Returns True if minimum required bond trade terms have been negotiated."""
        has_security = bool(self.isin or ((self.instrument or self.issuer) and (self.maturity or self.tenor)))
        has_terms = self.quantity is not None and (self.yield_value is not None or self.price is not None)
        return has_security and has_terms


# --------------------------------------------------------------------------
# 3. STACK MESSAGES, EVENTS, AND CANDIDATE MATCHING MODELS
# --------------------------------------------------------------------------

class StackMessage(BaseModel):
    """An individual message assigned to a deal stack with explainable audit data."""
    model_config = ConfigDict(extra="ignore")

    message_id: str
    sender: str
    message_text: str
    timestamp: str
    assignment_reason: str
    assignment_confidence: float
    assigned_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    reply_to_message_id: Optional[str] = None


class StackEvent(BaseModel):
    """A lifecycle transition or status change event on a deal stack."""
    model_config = ConfigDict(extra="ignore")

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    stack_id: str
    message_id: Optional[str] = None
    event_type: str
    previous_status: StackStatus
    new_status: StackStatus
    evidence: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class CandidateMatchScore(BaseModel):
    """Scoring detail for a candidate stack during message assignment."""
    model_config = ConfigDict(extra="ignore")

    stack_id: str
    total_score: float
    breakdown: Dict[str, float] = Field(default_factory=dict)
    reasons: List[str] = Field(default_factory=list)
    is_conflicting_bond: bool = False
    conflict_reason: Optional[str] = None


class StackAssignmentResult(BaseModel):
    """Comprehensive result of matching a message against active stacks."""
    model_config = ConfigDict(extra="ignore")

    message_id: str
    decision: AssignmentDecision
    assigned_stack_id: Optional[str] = None
    confidence_score: float = 0.0
    assignment_reason: str = ""
    candidate_matches: List[CandidateMatchScore] = Field(default_factory=list)
    requires_human_review: bool = False
    assigned_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    extracted_features: Optional[MessageBondFeatures] = None


# --------------------------------------------------------------------------
# 4. DEAL STACK CORE MODEL
# --------------------------------------------------------------------------

class DealStack(BaseModel):
    """
    Independent deal stack representing a single bond negotiation.
    Maintains multiple concurrent deal stacks within the same WhatsApp chat.
    """
    model_config = ConfigDict(extra="ignore")

    stack_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    chat_key: str
    chat_name: Optional[str] = None
    subject_fingerprint: str = ""
    issuer: Optional[str] = None
    instrument: Optional[str] = None
    industry: Optional[str] = None
    isin: Optional[str] = None
    maturity: Optional[str] = None
    tenor: Optional[str] = None
    coupon_rate: Optional[float] = None
    credit_rating: Optional[str] = None
    terms: DealTerms = Field(default_factory=DealTerms)

    # Lifecycle state
    status: StackStatus = StackStatus.PENDING
    internal_lifecycle_status: str = "INITIATED"
    stack_state: StackState = StackState.ACTIVE
    opened_at: str
    last_activity_at: str
    sealed_at: Optional[str] = None
    seal_reason: Optional[SealReason] = None
    matching_confidence: float = 1.0
    requires_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)

    # Assigned messages and lifecycle audit events
    messages: List[StackMessage] = Field(default_factory=list)
    events: List[StackEvent] = Field(default_factory=list)

    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())