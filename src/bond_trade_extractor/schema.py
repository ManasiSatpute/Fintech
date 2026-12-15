"""Canonical extraction schemas shared by the API, pipeline, and database."""

from enum import Enum
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DealStatus(str, Enum):
    CONCLUDED = "CONCLUDED"
    REJECTED = "REJECTED"
    PENDING = "PENDING"


class DealExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bond_identity_text: Optional[str] = None
    isin_text: Optional[str] = None
    partial_isin_text: Optional[str] = None
    issuer_text: Optional[str] = None
    maturity_text: Optional[str] = None
    coupon_rate: Optional[float] = None
    credit_rating: Optional[str] = None
    quantity_text: Optional[str] = None
    ytm: Optional[Union[float, str]] = None
    ytm_is_two_way: Optional[bool] = None
    price: Optional[float] = None
    settlement_text: Optional[str] = None
    owner_side: Optional[Literal["BUY", "SELL", "UNKNOWN"]] = None
    buyer_text: Optional[str] = None
    seller_text: Optional[str] = None
    rfq_id: Optional[str] = None
    package_note: Optional[str] = None
    is_indicative: Optional[bool] = None
    status: Optional[DealStatus] = None
    status_evidence: Optional[str] = None
    discard_reason: Optional[str] = None
    evidence: Optional[Dict[str, List[str]]] = None
    stack_id: Optional[str] = None
    evidence_message_ids: List[str] = Field(default_factory=list)
    deal_time: Optional[str] = None

    @field_validator("evidence_message_ids", mode="before")
    @classmethod
    def _coerce_none_evidence_message_ids(cls, value):
        return [] if value is None else value
    price_type: Optional[Literal["CLEAN", "DIRTY"]] = None
    spread: Optional[float] = None
    action: Optional[
        Literal["BUY", "SELL", "TWO_WAY", "INQUIRY", "AXE"]
    ] = None


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deals: List[DealExtraction] = Field(default_factory=list)
