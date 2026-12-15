"""
Dynamic Deal Stack Manager for WhatsApp Bond Trade Extraction.

Orchestrates multiple independent, simultaneous bond negotiations per WhatsApp chat.
Uses deterministic matching from deal_stack_matcher.py and models from deal_stack_models.py.

Key Responsibilities:
1. Per-chat isolation of active and sealed deal stacks.
2. Ingestion of parsed WhatsApp messages and assignment routing.
3. Accumulation of partial bond information across messages with field-level evidence.
4. Lifecycle state management with exactly 3 business statuses: PENDING, CONCLUDED, REJECTED.
5. Batch-end pending snapshots without premature rejection or stack loss.
6. Multi-upload negotiation continuity and idempotent duplicate protection.
7. Terminal status protection and audit trail for late-arriving messages.
"""

from __future__ import annotations

import copy
import logging
import re
import threading
import uuid
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import config
from .deal_stack_matcher import (
    _is_more_specific_maturity,
    _maturities_compatible,
    compute_subject_fingerprint,
    extract_bond_features,
    is_bare_acknowledgement_confirmation,
    match_message_to_stacks,
    quantities_match,
    _stack_activity_gap_seconds,
)
from .deal_stack_models import (
    AssignmentDecision,
    CandidateMatchScore,
    DealStack,
    DealTerms,
    MessageBondFeatures,
    SealReason,
    StackAssignmentResult,
    StackEvent,
    StackMessage,
    StackState,
    StackStatus,
)
from .lifecycle import (
    BUSINESS_STATUSES,
    LifecycleEngine,
    LifecycleEvent,
    LifecycleEventType,
    LifecycleStatus,
    is_bare_acknowledgement,
    to_business_status,
)

logger = logging.getLogger(__name__)


def _stack_has_identity_from_features(features: MessageBondFeatures) -> bool:
    return bool(
        features.isin
        or (
            (features.instrument or features.issuer)
            and (features.maturity or features.tenor or features.credit_rating)
        )
    )


class DealStackManager:
    """
    Manages and orchestrates concurrent deal stacks across multiple WhatsApp chats.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()

        # Keyed by chat_key (e.g. "CHAT:upload_123")
        self._active_stacks: Dict[str, List[DealStack]] = {}
        self._sealed_stacks: Dict[str, List[DealStack]] = {}
        self._unresolved_messages: Dict[str, List[Dict[str, Any]]] = {}
        self._noise_messages: Dict[str, List[Dict[str, Any]]] = {}

        # Message ID index to prevent duplicates and route replies (chat-isolated)
        self._message_to_stack_map: Dict[str, str] = {}
        self._seen_messages: Dict[str, StackAssignmentResult] = {}
        self._processed_message_ids: Set[str] = set()
        self._chat_processed_ids: Dict[str, Set[str]] = {}
        self._participant_last_stack: Dict[str, Dict[str, str]] = {}
        self._open_quote_author: Dict[str, Dict[str, str]] = {}
        self._open_quote_timestamp: Dict[str, Dict[str, str]] = {}

    # ----------------------------------------------------------------------
    # 1. CHAT KEY RESOLUTION & STACK ACCESS
    # ----------------------------------------------------------------------

    @staticmethod
    def get_chat_key(message: Mapping[str, Any]) -> str:
        """Resolve a consistent chat key from a message dictionary."""
        chat_key = message.get("chat_key")
        if chat_key:
            return str(chat_key)
        chat_id = message.get("chat_id") or "default"
        return f"CHAT:{chat_id}"

    def get_active_stacks(self, chat_key: Optional[str] = None) -> List[DealStack]:
        """Return all currently active deal stacks, optionally filtered by chat_key."""
        with self._lock:
            if chat_key is not None:
                return list(self._active_stacks.get(chat_key, []))
            all_active = []
            for stacks in self._active_stacks.values():
                all_active.extend(stacks)
            return all_active

    def get_sealed_stacks(self, chat_key: Optional[str] = None) -> List[DealStack]:
        """Return all sealed deal stacks, optionally filtered by chat_key."""
        with self._lock:
            if chat_key is not None:
                return list(self._sealed_stacks.get(chat_key, []))
            all_sealed = []
            for stacks in self._sealed_stacks.values():
                all_sealed.extend(stacks)
            return all_sealed

    def get_all_stacks(self, chat_key: Optional[str] = None) -> List[DealStack]:
        """Return both active and sealed deal stacks."""
        with self._lock:
            return self.get_active_stacks(chat_key) + self.get_sealed_stacks(chat_key)

    def get_stack(self, stack_id: str) -> Optional[DealStack]:
        """Look up a deal stack by stack_id across all chats."""
        with self._lock:
            for stacks in self._active_stacks.values():
                for s in stacks:
                    if s.stack_id == stack_id:
                        return s
            for stacks in self._sealed_stacks.values():
                for s in stacks:
                    if s.stack_id == stack_id:
                        return s
            return None

    def get_unresolved_messages(self, chat_key: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return unresolved messages requiring human review."""
        with self._lock:
            if chat_key is not None:
                return list(self._unresolved_messages.get(chat_key, []))
            all_unresolved = []
            for items in self._unresolved_messages.values():
                all_unresolved.extend(items)
            return all_unresolved

    def get_noise_messages(self, chat_key: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return noise / small-talk messages excluded from deal processing."""
        with self._lock:
            if chat_key is not None:
                return list(self._noise_messages.get(chat_key, []))
            all_noise = []
            for items in self._noise_messages.values():
                all_noise.extend(items)
            return all_noise

    # ----------------------------------------------------------------------
    # 2. MESSAGE PROCESSING AND STACK ROUTING
    # ----------------------------------------------------------------------

    def process_message(
        self,
        message: Mapping[str, Any] | MessageBondFeatures,
        chat_key: Optional[str] = None,
    ) -> StackAssignmentResult:
        """
        Process a single incoming WhatsApp message:
        1. Checks for duplicate message processing.
        2. Resolves chat partition and invokes deterministic matcher.
        3. Executes assignment decision (ASSIGN_EXISTING, NEW_STACK, UNRESOLVED, NOISE_EXCLUDED).
        4. Accumulates partial bond terms with field-level evidence.
        5. Evaluates lifecycle transitions (conclusion, rejection).
        """
        with self._lock:
            if isinstance(message, Mapping):
                original_message_id = str(message.get("message_id") or "")
                resolved_chat_key_outer = chat_key or self.get_chat_key(message)
                scoped_key_outer = f"{resolved_chat_key_outer}::{original_message_id}"
                chat_processed_outer = self._chat_processed_ids.setdefault(
                    resolved_chat_key_outer, set()
                )
                if original_message_id and (
                    original_message_id in chat_processed_outer
                    or scoped_key_outer in self._seen_messages
                ):
                    previous_res = (
                        self._seen_messages.get(scoped_key_outer)
                        or self._seen_messages.get(original_message_id)
                    )
                    if previous_res is not None:
                        return previous_res
                raw_text = str(message.get("message_text") or "")
                lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
                bond_lines = []
                shared_lines = []
                for line in lines:
                    line_features = extract_bond_features({
                        **dict(message),
                        "message_text": line,
                        "message_id": original_message_id,
                    })
                    if _stack_has_identity_from_features(line_features):
                        bond_lines.append((line, line_features))
                    else:
                        shared_lines.append(line)
                if len(bond_lines) > 1:
                    shared_features = (
                        extract_bond_features({
                            **dict(message),
                            "message_text": "\n".join(shared_lines),
                            "message_id": original_message_id,
                        })
                        if shared_lines
                        else None
                    )
                    result = None
                    effective_original_id = original_message_id or str(uuid.uuid4())
                    for line_index, (line, line_features) in enumerate(bond_lines, start=1):
                        line_features.message_text = line
                        sub_message_id = f"{effective_original_id}-line-{line_index}"
                        line_features.message_id = sub_message_id
                        if shared_features is not None:
                            if line_features.action is None and shared_features.action is not None:
                                line_features.action = shared_features.action
                            if line_features.settlement is None and shared_features.settlement is not None:
                                line_features.settlement = shared_features.settlement
                                line_features.settlement_date = shared_features.settlement_date
                                line_features.settlement_text = shared_features.settlement_text
                            if line_features.quantity is None and shared_features.quantity is not None:
                                line_features.quantity = shared_features.quantity
                                line_features.quantity_unit = shared_features.quantity_unit
                        result = self.process_message(
                            line_features,
                            chat_key=resolved_chat_key_outer,
                        )
                        assigned_stack_id = getattr(result, "assigned_stack_id", None)
                        if assigned_stack_id:
                            stack = self.get_stack(assigned_stack_id)
                            if stack:
                                if stack.messages:
                                    stack.messages[-1].message_id = original_message_id
                                if original_message_id:
                                    for event in stack.events:
                                        if event.message_id == sub_message_id:
                                            event.message_id = original_message_id
                                    for msg_ids in stack.terms.field_evidence.values():
                                        for idx, eid in enumerate(msg_ids):
                                            if eid == sub_message_id:
                                                msg_ids[idx] = original_message_id
                                    for items in stack.terms.detailed_field_evidence.values():
                                        for item in items:
                                            if item.get("message_id") == sub_message_id:
                                                item["message_id"] = original_message_id
                    if result is not None and original_message_id:
                        result.message_id = original_message_id
                        chat_processed_outer.add(original_message_id)
                        self._processed_message_ids.add(original_message_id)
                        self._seen_messages[scoped_key_outer] = result
                        self._seen_messages[original_message_id] = result
                    return result or StackAssignmentResult(
                        message_id=original_message_id,
                        decision=AssignmentDecision.UNRESOLVED,
                        assignment_reason="Multiple bond lines require separate stacks",
                        requires_human_review=True,
                    )

            if isinstance(message, MessageBondFeatures):
                features = message
                msg_dict: Mapping[str, Any] = {
                    "message_id": features.message_id,
                    "sender": features.sender,
                    "message_text": features.message_text,
                    "timestamp": features.timestamp,
                    "reply_to_message_id": features.reply_to_message_id,
                }
            else:
                msg_dict = message
                features = extract_bond_features(message)

            msg_id = features.message_id or str(uuid.uuid4())
            features.message_id = msg_id

            resolved_chat_key = chat_key or self.get_chat_key(msg_dict)
            chat_name = msg_dict.get("chat_name") or msg_dict.get("group_name") or resolved_chat_key
            assigned_at = datetime.now().isoformat()
            scoped_key = f"{resolved_chat_key}::{msg_id}"

            # Chat-isolated Idempotent Duplicate Protection: return previous result if message was already processed
            chat_processed = self._chat_processed_ids.setdefault(resolved_chat_key, set())
            if msg_id in chat_processed or scoped_key in self._seen_messages:
                previous_res = self._seen_messages.get(scoped_key) or self._seen_messages.get(msg_id)
                if previous_res is not None:
                    return previous_res

            chat_processed.add(msg_id)
            self._processed_message_ids.add(msg_id)

            # Retrieve active and historical stacks partitioned strictly by this chat
            active_stacks = self._active_stacks.setdefault(resolved_chat_key, [])
            sealed_stacks = self._sealed_stacks.setdefault(resolved_chat_key, [])

            stale_stacks = []
            for stack in list(active_stacks):
                gap = _stack_activity_gap_seconds(features.timestamp, stack)
                if gap is not None and gap > config.STACK_TIME_DECAY_HOURS * 3600:
                    stale_stacks.append(stack)
                    active_stacks.remove(stack)
                    stack.stack_state = StackState.SEALED
                    stack.seal_reason = SealReason.BATCH_END
                    stack.sealed_at = features.timestamp or stack.updated_at
                    stack.status = StackStatus.PENDING
                    sealed_stacks.append(stack)

            # Invoke deterministic matcher from deal_stack_matcher
            match_result = match_message_to_stacks(
                features,
                active_stacks=active_stacks,
                historical_stacks=sealed_stacks,
            )

            decision = match_result.decision

            if decision == AssignmentDecision.ASSIGN_EXISTING:
                target_stack_id = match_result.assigned_stack_id
                target_stack = self.get_stack(target_stack_id) if target_stack_id else None

                if target_stack is not None:
                    self._assign_message_to_stack(
                        stack=target_stack,
                        features=features,
                        reason=match_result.assignment_reason,
                        confidence=match_result.confidence_score,
                    )
                    self._message_to_stack_map[msg_id] = target_stack.stack_id
                else:
                    # If target stack wasn't found in memory, mark unresolved
                    match_result.decision = AssignmentDecision.UNRESOLVED
                    match_result.requires_human_review = True
                    match_result.assignment_reason = f"Target stack {target_stack_id} not found"
                    self._record_unresolved(resolved_chat_key, features, match_result)

            elif decision == AssignmentDecision.NEW_STACK:
                superseded = None
                for old_stack in list(active_stacks):
                    same_bond = (
                        (features.isin and features.isin == old_stack.terms.isin)
                        or (
                            features.instrument
                            and features.instrument == old_stack.terms.instrument
                            and features.maturity
                            and features.maturity == old_stack.terms.maturity
                        )
                        or (
                            features.issuer
                            and features.issuer == old_stack.terms.issuer
                            and features.maturity
                            and features.maturity == old_stack.terms.maturity
                        )
                    )
                    conflicting_terms = (
                        features.quantity is not None
                        and old_stack.terms.quantity is not None
                        and not quantities_match(
                            features.quantity,
                            features.quantity_unit,
                            old_stack.terms.quantity,
                            old_stack.terms.quantity_unit,
                        )
                    ) or (
                        features.price is not None
                        and old_stack.terms.price is not None
                        and abs(features.price - old_stack.terms.price) > 0.0001
                    )
                    if same_bond and conflicting_terms:
                        superseded = old_stack
                        break
                new_stack = self._create_new_stack(
                    chat_key=resolved_chat_key,
                    chat_name=chat_name,
                    features=features,
                    confidence=match_result.confidence_score,
                    reason=match_result.assignment_reason,
                )
                active_stacks.append(new_stack)
                if superseded is not None:
                    if superseded in active_stacks:
                        active_stacks.remove(superseded)
                    self.supersede_stack(
                        superseded.stack_id,
                        new_stack.stack_id,
                        "Same bond with conflicting terms from a different opening",
                    )
                if features.sender:
                    self._participant_last_stack.setdefault(
                        resolved_chat_key,
                        {},
                    )[features.sender] = new_stack.stack_id
                if features.price is not None or features.yield_value is not None:
                    self._open_quote_author.setdefault(
                        resolved_chat_key,
                        {},
                    )[new_stack.stack_id] = features.sender
                    self._open_quote_timestamp.setdefault(
                        resolved_chat_key,
                        {},
                    )[new_stack.stack_id] = features.timestamp or datetime.now().isoformat()
                self._message_to_stack_map[msg_id] = new_stack.stack_id
                match_result.assigned_stack_id = new_stack.stack_id

            elif decision == AssignmentDecision.UNRESOLVED:
                self._record_unresolved(resolved_chat_key, features, match_result)

            elif decision == AssignmentDecision.NOISE_EXCLUDED:
                self._noise_messages.setdefault(resolved_chat_key, []).append({
                    "message_id": msg_id,
                    "sender": features.sender,
                    "message_text": features.message_text,
                    "timestamp": features.timestamp,
                    "chat_key": resolved_chat_key,
                    "excluded_at": assigned_at,
                })

            self._seen_messages[scoped_key] = match_result
            self._seen_messages[msg_id] = match_result
            return match_result

    def process_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        chat_key: Optional[str] = None,
    ) -> List[StackAssignmentResult]:
        """
        Process an ordered sequence of WhatsApp messages for a chat upload.
        """
        results = []
        for msg in messages:
            res = self.process_message(msg, chat_key=chat_key)
            results.append(res)
        return results

    # ----------------------------------------------------------------------
    # 3. STACK CREATION & TERM ACCUMULATION
    # ----------------------------------------------------------------------

    def _create_new_stack(
        self,
        chat_key: str,
        chat_name: str,
        features: MessageBondFeatures,
        confidence: float,
        reason: str,
    ) -> DealStack:
        """Initialize a new independent DealStack for a negotiation."""
        now_iso = datetime.now().isoformat()
        opened_at = features.timestamp or now_iso
        tx_date = opened_at[:10] if len(opened_at) >= 10 else opened_at

        terms = DealTerms(
            isin=features.isin,
            issuer=features.issuer,
            instrument=features.instrument,
            industry=features.industry,
            maturity=str(features.maturity) if features.maturity else None,
            tenor=features.tenor,
            coupon_rate=features.coupon_rate,
            credit_rating=features.credit_rating,
            action=features.action,
            quantity=features.quantity,
            quantity_unit=features.quantity_unit,
            price=features.price,
            yield_value=features.yield_value,
            spread=features.spread,
            spread_raw=features.spread_raw,
            settlement=features.settlement,
            settlement_date=features.settlement_date,
            settlement_text=features.settlement_text,
            transaction_date=tx_date,
            counterparties=[features.sender] if features.sender else [],
        )

        # Track field-level evidence citations
        msg_id = features.message_id
        raw_msg = features.message_text
        sender_name = features.sender

        def _track_evidence(field_name: str, val: Any) -> None:
            terms.field_evidence.setdefault(field_name, []).append(msg_id)
            terms.detailed_field_evidence.setdefault(field_name, []).append({
                "message_id": msg_id,
                "value": val,
                "sender": sender_name,
                "timestamp": opened_at,
                "raw_text": raw_msg,
            })

        _track_evidence("transaction_date", tx_date)
        if features.isin:
            _track_evidence("isin", features.isin)
        if features.instrument:
            _track_evidence("instrument", features.instrument)
        if features.issuer:
            _track_evidence("issuer", features.issuer)
        if features.industry:
            _track_evidence("industry", features.industry)
        if features.maturity:
            _track_evidence("maturity", features.maturity)
        if features.tenor:
            _track_evidence("tenor", features.tenor)
        if features.credit_rating:
            _track_evidence("credit_rating", features.credit_rating)
        if features.coupon_rate is not None:
            _track_evidence("coupon_rate", features.coupon_rate)
        if features.quantity is not None:
            _track_evidence("quantity", features.quantity)
            terms.quantity_history.append({
                "quantity": features.quantity,
                "quantity_unit": features.quantity_unit,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": opened_at,
            })
        if features.yield_value is not None:
            _track_evidence("yield_value", features.yield_value)
            terms.yield_history.append({
                "yield_value": features.yield_value,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": opened_at,
            })
        if features.price is not None:
            _track_evidence("price", features.price)
            terms.price_history.append({
                "price": features.price,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": opened_at,
            })
        if features.spread is not None:
            _track_evidence("spread", features.spread)
            terms.spread_history.append({
                "spread": features.spread,
                "spread_raw": features.spread_raw,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": opened_at,
            })
        if features.settlement:
            _track_evidence("settlement", features.settlement)
            terms.settlement_history.append({
                "settlement": features.settlement,
                "settlement_date": features.settlement_date,
                "settlement_text": features.settlement_text,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": opened_at,
            })

        if features.explicit_buyer:
            terms.buyer = features.explicit_buyer
            _track_evidence("buyer", features.explicit_buyer)
        if features.explicit_seller:
            terms.seller = features.explicit_seller
            _track_evidence("seller", features.explicit_seller)
        if features.action == "SELL" and features.sender and not terms.seller:
            terms.seller = features.sender
            _track_evidence("seller", features.sender)
        elif features.action == "BUY" and features.sender and not terms.buyer:
            terms.buyer = features.sender
            _track_evidence("buyer", features.sender)

        fingerprint = compute_subject_fingerprint(terms)
        terms.subject_fingerprint = fingerprint

        stack_msg = StackMessage(
            message_id=msg_id,
            sender=features.sender,
            message_text=features.message_text,
            timestamp=opened_at,
            assignment_reason=f"Initiated deal stack: {reason}",
            assignment_confidence=confidence,
            assigned_at=now_iso,
            reply_to_message_id=features.reply_to_message_id,
        )

        # Infer initial internal lifecycle status
        initial_internal = LifecycleStatus.INITIATED.value
        if features.lifecycle_event_type == LifecycleEventType.NEGOTIATION.value:
            initial_internal = LifecycleStatus.NEGOTIATING.value

        init_event = StackEvent(
            stack_id=str(uuid.uuid4()),
            message_id=msg_id,
            event_type="STACK_OPENED",
            previous_status=StackStatus.PENDING,
            new_status=StackStatus.PENDING,
            evidence=features.message_text,
            created_at=now_iso,
        )

        stack = DealStack(
            stack_id=init_event.stack_id,
            chat_key=chat_key,
            chat_name=chat_name,
            subject_fingerprint=fingerprint,
            issuer=features.issuer,
            instrument=features.instrument,
            industry=features.industry,
            isin=features.isin,
            maturity=str(features.maturity) if features.maturity else None,
            tenor=features.tenor,
            coupon_rate=features.coupon_rate,
            credit_rating=features.credit_rating,
            terms=terms,
            status=StackStatus.PENDING,
            internal_lifecycle_status=initial_internal,
            stack_state=StackState.ACTIVE,
            opened_at=opened_at,
            last_activity_at=opened_at,
            matching_confidence=confidence,
            messages=[stack_msg],
            events=[init_event],
            created_at=now_iso,
            updated_at=now_iso,
        )

        return stack

    def _assign_message_to_stack(
        self,
        stack: DealStack,
        features: MessageBondFeatures,
        reason: str,
        confidence: float,
    ) -> None:
        """
        Append a message to an existing stack, accumulate terms without overwriting
        established fields with missing information, and evaluate lifecycle transitions
        using the deterministic LifecycleEngine.
        """
        now_iso = datetime.now().isoformat()
        msg_id = features.message_id
        msg_timestamp = features.timestamp or now_iso

        # Late-Arriving Message Check:
        is_sealed = stack.stack_state == StackState.SEALED
        is_late = False
        try:
            if stack.last_activity_at and msg_timestamp:
                msg_dt = datetime.fromisoformat(msg_timestamp)
                last_dt = datetime.fromisoformat(stack.last_activity_at)
                if msg_dt < last_dt:
                    is_late = True
        except (ValueError, TypeError):
            pass

        stack_msg = StackMessage(
            message_id=msg_id,
            sender=features.sender,
            message_text=features.message_text,
            timestamp=msg_timestamp,
            assignment_reason=f"{reason} (late-arriving)" if is_late else reason,
            assignment_confidence=confidence,
            assigned_at=now_iso,
            reply_to_message_id=features.reply_to_message_id,
        )
        stack.messages.append(stack_msg)
        if features.sender:
            participant_map = self._participant_last_stack.setdefault(
                stack.chat_key,
                {},
            )
            participant_map[features.sender] = stack.stack_id
            if features.sender not in stack.terms.counterparties:
                stack.terms.counterparties.append(features.sender)
        if features.price is not None or features.yield_value is not None:
            quote_map = self._open_quote_author.setdefault(
                stack.chat_key,
                {},
            )
            timestamp_map = self._open_quote_timestamp.setdefault(
                stack.chat_key,
                {},
            )
            quote_map[stack.stack_id] = features.sender
            timestamp_map[stack.stack_id] = msg_timestamp

        if not is_late and msg_timestamp > stack.last_activity_at:
            stack.last_activity_at = msg_timestamp
        stack.updated_at = now_iso

        # Build structured LifecycleEvent for LifecycleEngine validation
        raw_lifecycle_type = features.lifecycle_event_type or LifecycleEventType.NO_LIFECYCLE_CHANGE.value
        try:
            event_enum = LifecycleEventType(raw_lifecycle_type)
        except ValueError:
            event_enum = LifecycleEventType.NO_LIFECYCLE_CHANGE

        if is_bare_acknowledgement(features.message_text):
            event_enum = (
                LifecycleEventType.DEAL_CONFIRMED
                if is_bare_acknowledgement_confirmation(features, stack)
                else LifecycleEventType.AMBIGUOUS
            )

        lc_event = LifecycleEvent(
            event_type=event_enum,
            message_id=msg_id,
            chat_key=stack.chat_key,
            reply_to_message_id=features.reply_to_message_id,
            event_timestamp=msg_timestamp,
            isin=features.isin,
            issuer=features.issuer,
            action=features.action if features.action in ("BUY", "SELL", "TWO_WAY") else None,
            quantity=features.quantity,
            ytm=features.yield_value,
            price=features.price,
            evidence_text=features.message_text,
            confidence_score=max(confidence, config.REVIEW_CONFIDENCE_THRESHOLD) if event_enum != LifecycleEventType.AMBIGUOUS else 0.4,
            requires_review=(event_enum == LifecycleEventType.AMBIGUOUS),
            is_correction=(event_enum == LifecycleEventType.TRADE_CORRECTED),
            correction_reason=(
                "Explicit correction signal in message"
                if event_enum == LifecycleEventType.TRADE_CORRECTED
                else None
            ),
        )

        # Terminal Status Protection: if stack is already SEALED, never regress terminal
        # business status (CONCLUDED / REJECTED) or silently overwrite established terms
        # with late-arriving / conflicting messages.
        if is_sealed:
            self._record_post_seal_observations(stack, features, msg_timestamp, is_late=is_late)
            audit_event = StackEvent(
                stack_id=stack.stack_id,
                message_id=msg_id,
                event_type="MESSAGE_APPENDED_TO_SEALED_STACK",
                previous_status=stack.status,
                new_status=stack.status,
                evidence=f"Late-arriving message appended: {features.message_text}",
                created_at=now_iso,
            )
            stack.events.append(audit_event)
            if event_enum == LifecycleEventType.TRADE_CORRECTED:
                stack.requires_review = True
                msg_note = f"Correction signal received on sealed stack ({msg_id}): {features.message_text}"
                if msg_note not in stack.review_reasons:
                    stack.review_reasons.append(msg_note)
                stack.events.append(
                    StackEvent(
                        stack_id=stack.stack_id,
                        message_id=msg_id,
                        event_type="CORRECTION_FLAGGED_FOR_REVIEW",
                        previous_status=stack.status,
                        new_status=stack.status,
                        evidence=features.message_text,
                        created_at=now_iso,
                    )
                )
            return

        # Accumulate Terms across ACTIVE messages
        self._accumulate_terms(stack, features)

        # Evaluate transition using LifecycleEngine
        current_lc = stack.internal_lifecycle_status or LifecycleStatus.INITIATED.value
        transition = LifecycleEngine.validate_transition(
            current_lc,
            lc_event,
            last_update_timestamp=stack.last_activity_at if is_late else None,
        )

        if transition.requires_review:
            stack.requires_review = True
            if transition.reason and transition.reason not in stack.review_reasons:
                stack.review_reasons.append(transition.reason)

        target_business = to_business_status(transition.new_status)

        if target_business == StackStatus.CONCLUDED.value:
            has_terms = bool(
                stack.terms.isin
                or stack.terms.instrument
                or stack.terms.issuer
                or stack.terms.yield_value is not None
                or stack.terms.price is not None
            )
            if has_terms:
                stack.internal_lifecycle_status = LifecycleStatus.CONCLUDED.value
                self.conclude_stack(
                    stack.stack_id,
                    message_id=msg_id,
                    evidence=features.message_text,
                    transaction_timestamp=msg_timestamp,
                )
            else:
                stack.internal_lifecycle_status = LifecycleStatus.PENDING_CONFIRMATION.value
                stack.requires_review = True
                stack.events.append(
                    StackEvent(
                        stack_id=stack.stack_id,
                        message_id=msg_id,
                        event_type="AWAITING_CONFIRMATION",
                        previous_status=StackStatus.PENDING,
                        new_status=StackStatus.PENDING,
                        evidence=features.message_text,
                        created_at=now_iso,
                    )
                )
        elif target_business == StackStatus.REJECTED.value:
            stack.internal_lifecycle_status = LifecycleStatus.CANCELLED.value
            self.reject_stack(
                stack.stack_id,
                message_id=msg_id,
                evidence=features.message_text,
            )
        else:
            stack.internal_lifecycle_status = transition.new_status.value
            stack.status = StackStatus.PENDING
            if event_enum in (
                LifecycleEventType.NEGOTIATION,
                LifecycleEventType.INQUIRY,
                LifecycleEventType.AWAITING_CONFIRMATION,
                LifecycleEventType.TRADE_ON_HOLD,
                LifecycleEventType.AMBIGUOUS,
                LifecycleEventType.TRADE_CORRECTED,
            ):
                event_name = (
                    "NEGOTIATION_UPDATE"
                    if event_enum == LifecycleEventType.NEGOTIATION
                    else event_enum.value
                )
                stack.events.append(
                    StackEvent(
                        stack_id=stack.stack_id,
                        message_id=msg_id,
                        event_type=event_name,
                        previous_status=StackStatus.PENDING,
                        new_status=StackStatus.PENDING,
                        evidence=features.message_text,
                        created_at=now_iso,
                    )
                )

    def _record_post_seal_observations(
        self,
        stack: DealStack,
        features: MessageBondFeatures,
        msg_timestamp: str,
        is_late: bool = False,
    ) -> None:
        """
        Record financial values and fill missing/compatible details arriving after a
        stack is SEALED without mutating confirmed conflicting terms or regressing status.
        """
        msg_id = features.message_id
        terms = stack.terms
        raw_msg = features.message_text
        sender_name = features.sender

        def _track_evidence(field_name: str, val: Any) -> None:
            terms.field_evidence.setdefault(field_name, []).append(msg_id)
            terms.detailed_field_evidence.setdefault(field_name, []).append({
                "message_id": msg_id,
                "value": val,
                "sender": sender_name,
                "timestamp": msg_timestamp,
                "post_seal": True,
                "raw_text": raw_msg,
            })

        def _append_conflict(field: str, existing: Any, incoming: Any) -> None:
            terms.has_conflicting_terms = True
            terms.conflicting_terms.append({
                "field": field,
                "existing_value": existing,
                "incoming_value": incoming,
                "message_id": msg_id,
                "sender": sender_name,
                "timestamp": msg_timestamp,
                "post_seal": True,
                "raw_text": raw_msg,
            })

        # Chronological post-conclusion confirmations can populate missing fields
        # and refine partial identity fields (e.g. '2029' -> '2029-06-15').
        if not is_late and stack.status == StackStatus.CONCLUDED:
            if features.explicit_buyer and not terms.buyer:
                terms.buyer = features.explicit_buyer
                _track_evidence("buyer", features.explicit_buyer)
            if features.explicit_seller and not terms.seller:
                terms.seller = features.explicit_seller
                _track_evidence("seller", features.explicit_seller)
            if features.maturity and (
                not terms.maturity
                or _is_more_specific_maturity(features.maturity, terms.maturity)
            ):
                terms.maturity = str(features.maturity)
                stack.maturity = str(features.maturity)
                _track_evidence("maturity", features.maturity)
            if features.coupon_rate is not None and terms.coupon_rate is None:
                terms.coupon_rate = features.coupon_rate
                stack.coupon_rate = features.coupon_rate
                _track_evidence("coupon_rate", features.coupon_rate)
            if features.credit_rating and not terms.credit_rating:
                terms.credit_rating = features.credit_rating
                stack.credit_rating = features.credit_rating
                _track_evidence("credit_rating", features.credit_rating)
            if features.industry and not terms.industry:
                terms.industry = features.industry
                stack.industry = features.industry
                _track_evidence("industry", features.industry)
            if features.settlement or features.settlement_date:
                incoming_settle = features.settlement or "OTHER"
                if not terms.settlement:
                    terms.settlement = incoming_settle
                if features.settlement_date and not terms.settlement_date:
                    terms.settlement_date = features.settlement_date
                if features.settlement_text and (
                    not terms.settlement_text
                    or (
                        features.settlement in {"T0", "T1", "T2"}
                        and "t+" not in terms.settlement_text.casefold()
                    )
                ):
                    terms.settlement_text = features.settlement_text
                _track_evidence("settlement", features.settlement_date or incoming_settle)
                terms.settlement_history.append({
                    "settlement": incoming_settle,
                    "settlement_date": features.settlement_date,
                    "settlement_text": features.settlement_text,
                    "sender": sender_name,
                    "message_id": msg_id,
                    "timestamp": msg_timestamp,
                    "post_seal": True,
                })

        if features.price is not None:
            terms.price_history.append({
                "price": features.price,
                "sender": sender_name,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
                "post_seal": True,
            })
            if not is_late and stack.status == StackStatus.CONCLUDED and terms.price is None:
                terms.price = features.price
                _track_evidence("price", features.price)
            elif terms.price is not None and abs(features.price - terms.price) > 0.0001:
                _append_conflict("price", terms.price, features.price)

        if features.yield_value is not None:
            terms.yield_history.append({
                "yield_value": features.yield_value,
                "sender": sender_name,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
                "post_seal": True,
            })
            prior_yield_explicit = any(
                re.search(r"\b(?:ytm|yield)\b", str(item.get("raw_text") or ""), re.I)
                for item in terms.detailed_field_evidence.get("yield_value", [])
            )
            incoming_yield_explicit = bool(
                re.search(r"\b(?:ytm|yield)\b", raw_msg, re.I)
            )
            clarifies_provisional_quote_as_price = (
                not is_late
                and stack.status == StackStatus.CONCLUDED
                and incoming_yield_explicit
                and not prior_yield_explicit
                and terms.price is not None
                and terms.yield_value is not None
                and abs(terms.price - terms.yield_value) <= 0.0001
            )
            if not is_late and stack.status == StackStatus.CONCLUDED and (
                terms.yield_value is None or clarifies_provisional_quote_as_price
            ):
                logger.info(
                    "Updating stack %s yield_value=%.4f (clarifies prior quote %.4f now recorded as price=%.4f)",
                    stack.stack_id,
                    features.yield_value,
                    terms.yield_value if terms.yield_value is not None else -1.0,
                    terms.price if terms.price is not None else -1.0,
                )
                terms.yield_value = features.yield_value
                _track_evidence("yield_value", features.yield_value)
            elif terms.yield_value is not None and abs(features.yield_value - terms.yield_value) > 0.0001:
                _append_conflict("yield_value", terms.yield_value, features.yield_value)

        if features.quantity is not None:
            terms.quantity_history.append({
                "quantity": features.quantity,
                "quantity_unit": features.quantity_unit,
                "sender": sender_name,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
                "post_seal": True,
            })
            if (
                terms.quantity is not None
                and not quantities_match(
                    features.quantity,
                    features.quantity_unit,
                    terms.quantity,
                    terms.quantity_unit,
                )
            ):
                _append_conflict("quantity", terms.quantity, features.quantity)

        stack.subject_fingerprint = compute_subject_fingerprint(terms)
        terms.subject_fingerprint = stack.subject_fingerprint

        if terms.has_conflicting_terms:
            stack.requires_review = True
            note = f"Post-seal conflicting term(s) recorded from message {msg_id}"
            if note not in stack.review_reasons:
                stack.review_reasons.append(note)

    def _accumulate_terms(self, stack: DealStack, features: MessageBondFeatures) -> None:
        """
        Accumulate extracted bond features into an ACTIVE stack's terms without
        silently overwriting established identity fields or losing conflicting terms.
        """
        msg_id = features.message_id
        msg_timestamp = features.timestamp or datetime.now().isoformat()
        raw_msg = features.message_text
        sender_name = features.sender
        terms = stack.terms

        def _track_evidence(field_name: str, val: Any) -> None:
            terms.field_evidence.setdefault(field_name, []).append(msg_id)
            terms.detailed_field_evidence.setdefault(field_name, []).append({
                "message_id": msg_id,
                "value": val,
                "sender": sender_name,
                "timestamp": msg_timestamp,
                "raw_text": raw_msg,
            })

        def _record_conflict(field_name: str, existing_val: Any, incoming_val: Any) -> None:
            terms.has_conflicting_terms = True
            terms.conflicting_terms.append({
                "field": field_name,
                "existing_value": existing_val,
                "incoming_value": incoming_val,
                "message_id": msg_id,
                "sender": sender_name,
                "timestamp": msg_timestamp,
                "post_seal": False,
                "raw_text": raw_msg,
            })

        def _identity_value(value: Any) -> str:
            return " ".join(str(value).casefold().split())

        def _accumulate_identity_dimension(field_name: str, incoming_value: Any) -> None:
            if incoming_value is None:
                return
            if field_name == "maturity":
                incoming_value = str(incoming_value)
            existing_value = getattr(terms, field_name)
            if not existing_value:
                setattr(terms, field_name, incoming_value)
                setattr(stack, field_name, incoming_value)
                _track_evidence(field_name, incoming_value)
            elif field_name == "maturity" and _maturities_compatible(existing_value, incoming_value):
                if _is_more_specific_maturity(incoming_value, existing_value):
                    setattr(terms, field_name, incoming_value)
                    setattr(stack, field_name, incoming_value)
                _track_evidence(field_name, incoming_value)
            elif _identity_value(existing_value) != _identity_value(incoming_value):
                _record_conflict(field_name, existing_value, incoming_value)

        # ISIN
        if features.isin:
            if not terms.isin:
                terms.isin = features.isin
                stack.isin = features.isin
                _track_evidence("isin", features.isin)
            elif features.isin != terms.isin:
                _record_conflict("isin", terms.isin, features.isin)
                _track_evidence("isin", features.isin)

        for field_name in (
            "instrument",
            "issuer",
            "industry",
            "maturity",
            "tenor",
            "credit_rating",
        ):
            _accumulate_identity_dimension(
                field_name,
                getattr(features, field_name),
            )

        # Coupon Rate
        if features.coupon_rate is not None:
            if terms.coupon_rate is None:
                terms.coupon_rate = features.coupon_rate
                stack.coupon_rate = features.coupon_rate
                _track_evidence("coupon_rate", features.coupon_rate)
            elif abs(features.coupon_rate - terms.coupon_rate) > 0.01:
                _record_conflict("coupon_rate", terms.coupon_rate, features.coupon_rate)

        # Quantity
        if features.quantity is not None:
            if (
                terms.quantity is not None
                and not quantities_match(
                    features.quantity,
                    features.quantity_unit,
                    terms.quantity,
                    terms.quantity_unit,
                )
            ):
                _record_conflict("quantity", terms.quantity, features.quantity)
            terms.quantity = features.quantity
            if features.quantity_unit:
                terms.quantity_unit = features.quantity_unit
            _track_evidence("quantity", features.quantity)
            terms.quantity_history.append({
                "quantity": features.quantity,
                "quantity_unit": features.quantity_unit,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
            })

        # Yield Quote / Counteroffer level
        if features.yield_value is not None:
            terms.yield_value = features.yield_value
            _track_evidence("yield_value", features.yield_value)
            terms.yield_history.append({
                "yield_value": features.yield_value,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
            })

        # Clean Price
        if features.price is not None:
            terms.price = features.price
            _track_evidence("price", features.price)
            terms.price_history.append({
                "price": features.price,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
            })

        # Spread
        if features.spread is not None:
            terms.spread = features.spread
            if features.spread_raw:
                terms.spread_raw = features.spread_raw
            _track_evidence("spread", features.spread)
            terms.spread_history.append({
                "spread": features.spread,
                "spread_raw": features.spread_raw,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
            })

        # Settlement details
        if features.settlement:
            if terms.settlement and features.settlement != terms.settlement:
                _record_conflict("settlement", terms.settlement, features.settlement)
            terms.settlement = features.settlement
            if features.settlement_date:
                terms.settlement_date = features.settlement_date
            if features.settlement_text:
                terms.settlement_text = features.settlement_text
            _track_evidence("settlement", features.settlement)
            terms.settlement_history.append({
                "settlement": features.settlement,
                "settlement_date": features.settlement_date,
                "settlement_text": features.settlement_text,
                "sender": features.sender,
                "message_id": msg_id,
                "timestamp": msg_timestamp,
            })

        # Action & Trading Sides
        if features.action and not terms.action:
            terms.action = features.action

        if features.explicit_buyer and not terms.buyer:
            terms.buyer = features.explicit_buyer
            _track_evidence("buyer", features.explicit_buyer)
        if features.explicit_seller and not terms.seller:
            terms.seller = features.explicit_seller
            _track_evidence("seller", features.explicit_seller)

        if features.sender:
            if features.sender not in terms.counterparties:
                terms.counterparties.append(features.sender)

            if features.action == "SELL" and not terms.seller:
                terms.seller = features.sender
                _track_evidence("seller", features.sender)
            elif features.action == "BUY" and not terms.buyer:
                terms.buyer = features.sender
                _track_evidence("buyer", features.sender)
            elif len(terms.counterparties) >= 2:
                # If one side is known, associate second counterparty with opposite side
                if terms.action == "SELL" and terms.seller and not terms.buyer and features.sender != terms.seller:
                    terms.buyer = features.sender
                    _track_evidence("buyer", features.sender)
                elif terms.action == "BUY" and terms.buyer and not terms.seller and features.sender != terms.buyer:
                    terms.seller = features.sender
                    _track_evidence("seller", features.sender)

        # Update Fingerprint
        stack.subject_fingerprint = compute_subject_fingerprint(terms)
        terms.subject_fingerprint = stack.subject_fingerprint

    def validate_stack(self, stack: DealStack) -> Tuple[bool, List[str]]:
        """
        Validate accumulated deal terms against core financial sanity rules:
        1. Buyer != Seller.
        2. Reasonable yield and price ranges.
        3. Strictly positive quantities.
        """
        issues = []
        terms = stack.terms

        if terms.buyer and terms.seller and terms.buyer.strip().casefold() == terms.seller.strip().casefold():
            issues.append(f"Invalid counterparty: buyer and seller are identical ('{terms.buyer}')")

        if terms.yield_value is not None:
            if not (0.0 <= terms.yield_value <= 50.0):
                issues.append(f"Yield {terms.yield_value}% is outside plausible range [0.0%, 50.0%]")

        if terms.price is not None:
            if not (0.0 < terms.price <= 300.0):
                issues.append(f"Clean price {terms.price} is outside plausible range (0.0, 300.0]")

        if terms.quantity is not None and terms.quantity <= 0:
            issues.append(f"Quantity must be strictly positive (got {terms.quantity})")

        is_valid = len(issues) == 0
        return is_valid, issues

    def _record_unresolved(
        self,
        chat_key: str,
        features: MessageBondFeatures,
        match_result: StackAssignmentResult,
    ) -> None:
        """Store unresolved messages with candidate scores for human review."""
        record = {
            "message_id": features.message_id,
            "sender": features.sender,
            "message_text": features.message_text,
            "timestamp": features.timestamp,
            "chat_key": chat_key,
            "assignment_reason": match_result.assignment_reason,
            "confidence_score": match_result.confidence_score,
            "candidate_matches": [c.model_dump() for c in match_result.candidate_matches],
            "recorded_at": datetime.now().isoformat(),
        }
        self._unresolved_messages.setdefault(chat_key, []).append(record)

    # ----------------------------------------------------------------------
    # 4. LIFECYCLE OPERATIONS: CONCLUDE, REJECT, SUPERSEDE, SNAPSHOT
    # ----------------------------------------------------------------------

    def conclude_stack(
        self,
        stack_id: str,
        message_id: Optional[str] = None,
        evidence: str = "",
        transaction_timestamp: Optional[str] = None,
    ) -> Optional[DealStack]:
        """
        Explicitly mark a deal stack as CONCLUDED, seal it, and move to sealed_stacks.
        Terminal status protection prevents accidental reopening.
        """
        with self._lock:
            stack = self.get_stack(stack_id)
            if not stack:
                logger.warning("Cannot conclude stack: stack_id %s not found", stack_id)
                return None

            if stack.stack_state == StackState.SEALED and stack.status in (
                StackStatus.CONCLUDED,
                StackStatus.REJECTED,
            ):
                logger.warning("Stack %s is already in terminal status %s", stack_id, stack.status.value)
                return stack

            now_iso = datetime.now().isoformat()
            prev_status = stack.status

            stack.status = StackStatus.CONCLUDED
            stack.internal_lifecycle_status = LifecycleStatus.CONCLUDED.value
            stack.stack_state = StackState.SEALED
            stack.seal_reason = SealReason.EXPLICIT_CONCLUSION
            stack.sealed_at = now_iso
            stack.updated_at = now_iso

            if transaction_timestamp:
                tx_date = transaction_timestamp[:10] if len(transaction_timestamp) >= 10 else transaction_timestamp
                stack.terms.transaction_date = tx_date
                if message_id:
                    stack.terms.field_evidence.setdefault("transaction_date", []).append(message_id)
                    stack.terms.detailed_field_evidence.setdefault("transaction_date", []).append({
                        "message_id": message_id,
                        "value": tx_date,
                        "sender": "",
                        "timestamp": transaction_timestamp,
                        "raw_text": evidence,
                    })

            event = StackEvent(
                stack_id=stack.stack_id,
                message_id=message_id,
                event_type="DEAL_CONFIRMED",
                previous_status=prev_status,
                new_status=StackStatus.CONCLUDED,
                evidence=evidence or "Explicit conclusion confirmed",
                created_at=now_iso,
            )
            stack.events.append(event)

            # Move from active to sealed
            active_list = self._active_stacks.get(stack.chat_key, [])
            if stack in active_list:
                active_list.remove(stack)
                self._sealed_stacks.setdefault(stack.chat_key, []).append(stack)

            return stack

    def reject_stack(
        self,
        stack_id: str,
        message_id: Optional[str] = None,
        evidence: str = "",
    ) -> Optional[DealStack]:
        """
        Explicitly mark a deal stack as REJECTED, seal it, and move to sealed_stacks.
        Terminal status protection prevents accidental reopening.
        """
        with self._lock:
            stack = self.get_stack(stack_id)
            if not stack:
                logger.warning("Cannot reject stack: stack_id %s not found", stack_id)
                return None

            if stack.stack_state == StackState.SEALED and stack.status in (
                StackStatus.CONCLUDED,
                StackStatus.REJECTED,
            ):
                logger.warning("Stack %s is already in terminal status %s", stack_id, stack.status.value)
                return stack

            now_iso = datetime.now().isoformat()
            prev_status = stack.status

            stack.status = StackStatus.REJECTED
            stack.internal_lifecycle_status = LifecycleStatus.CANCELLED.value
            stack.stack_state = StackState.SEALED
            stack.seal_reason = SealReason.EXPLICIT_REJECTION
            stack.sealed_at = now_iso
            stack.updated_at = now_iso

            event = StackEvent(
                stack_id=stack.stack_id,
                message_id=message_id,
                event_type="TRADE_REJECTED",
                previous_status=prev_status,
                new_status=StackStatus.REJECTED,
                evidence=evidence or "Explicit rejection or cancellation",
                created_at=now_iso,
            )
            stack.events.append(event)

            active_list = self._active_stacks.get(stack.chat_key, [])
            if stack in active_list:
                active_list.remove(stack)
                self._sealed_stacks.setdefault(stack.chat_key, []).append(stack)

            return stack

    def recompute_stack_lifecycle(self, stack_id: str) -> Optional[DealStack]:
        """
        Infer transaction state across all assigned messages in chronological order
        using the deterministic LifecycleEngine and enforce strictly PENDING,
        CONCLUDED, or REJECTED business status.
        """
        with self._lock:
            stack = self.get_stack(stack_id)
            if not stack:
                return None

            if stack.stack_state == StackState.SEALED and stack.status in (
                StackStatus.CONCLUDED,
                StackStatus.REJECTED,
            ):
                return stack

            ordered = sorted(stack.messages, key=lambda m: m.timestamp)
            current_lc = LifecycleStatus.INITIATED
            for idx, msg in enumerate(ordered):
                feats = extract_bond_features({
                    "message_id": msg.message_id,
                    "sender": msg.sender,
                    "message_text": msg.message_text,
                    "timestamp": msg.timestamp,
                    "reply_to_message_id": msg.reply_to_message_id,
                })
                try:
                    evt_enum = LifecycleEventType(
                        feats.lifecycle_event_type or LifecycleEventType.NO_LIFECYCLE_CHANGE.value
                    )
                except ValueError:
                    evt_enum = LifecycleEventType.NO_LIFECYCLE_CHANGE

                lc_event = LifecycleEvent(
                    event_type=evt_enum,
                    message_id=msg.message_id,
                    chat_key=stack.chat_key,
                    reply_to_message_id=msg.reply_to_message_id,
                    event_timestamp=msg.timestamp,
                    evidence_text=msg.message_text,
                    confidence_score=max(msg.assignment_confidence, config.REVIEW_CONFIDENCE_THRESHOLD)
                    if evt_enum != LifecycleEventType.AMBIGUOUS
                    else 0.4,
                    is_correction=(evt_enum == LifecycleEventType.TRADE_CORRECTED),
                    correction_reason="Explicit correction" if evt_enum == LifecycleEventType.TRADE_CORRECTED else None,
                )
                prev_ts = ordered[idx - 1].timestamp if idx > 0 else None
                res = LifecycleEngine.validate_transition(current_lc, lc_event, last_update_timestamp=prev_ts)
                current_lc = res.new_status
                if to_business_status(current_lc) == StackStatus.CONCLUDED.value:
                    return self.conclude_stack(
                        stack.stack_id,
                        message_id=msg.message_id,
                        evidence=msg.message_text,
                        transaction_timestamp=msg.timestamp,
                    )
                if to_business_status(current_lc) == StackStatus.REJECTED.value:
                    return self.reject_stack(
                        stack.stack_id,
                        message_id=msg.message_id,
                        evidence=msg.message_text,
                    )

            stack.internal_lifecycle_status = current_lc.value
            stack.status = StackStatus.PENDING
            return stack

    def resolve_unresolved_message(
        self,
        message_id: str,
        chat_key: str,
        target_stack_id: Optional[str] = None,
        create_new_stack: bool = False,
    ) -> Optional[StackAssignmentResult]:
        """
        Manually resolve an ambiguous / unresolved message from the human review queue
        either into a chosen target stack or into a newly opened deal stack.
        """
        with self._lock:
            queue = self._unresolved_messages.get(chat_key, [])
            record = next((item for item in queue if item.get("message_id") == message_id), None)
            if record is None:
                return None

            features = extract_bond_features({
                "message_id": record["message_id"],
                "sender": record["sender"],
                "message_text": record["message_text"],
                "timestamp": record.get("timestamp"),
            })

            if create_new_stack:
                new_stack = self._create_new_stack(
                    chat_key=chat_key,
                    chat_name=chat_key,
                    features=features,
                    confidence=1.0,
                    reason="Manually resolved as new deal stack",
                )
                self._active_stacks.setdefault(chat_key, []).append(new_stack)
                self._message_to_stack_map[message_id] = new_stack.stack_id
                queue.remove(record)
                result = StackAssignmentResult(
                    message_id=message_id,
                    decision=AssignmentDecision.NEW_STACK,
                    assigned_stack_id=new_stack.stack_id,
                    confidence_score=1.0,
                    assignment_reason="Human review opened new stack",
                    requires_human_review=False,
                    extracted_features=features,
                )
                self._seen_messages[f"{chat_key}::{message_id}"] = result
                return result

            if target_stack_id:
                target_stack = self.get_stack(target_stack_id)
                if target_stack is None or target_stack.chat_key != chat_key:
                    return None
                self._assign_message_to_stack(
                    stack=target_stack,
                    features=features,
                    reason="Human review assigned message to stack",
                    confidence=1.0,
                )
                self._message_to_stack_map[message_id] = target_stack.stack_id
                queue.remove(record)
                result = StackAssignmentResult(
                    message_id=message_id,
                    decision=AssignmentDecision.ASSIGN_EXISTING,
                    assigned_stack_id=target_stack.stack_id,
                    confidence_score=1.0,
                    assignment_reason="Human review assigned to existing stack",
                    requires_human_review=False,
                    extracted_features=features,
                )
                self._seen_messages[f"{chat_key}::{message_id}"] = result
                return result

            return None

    def supersede_stack(
        self,
        stack_id: str,
        superseding_stack_id: str,
        reason: str = "",
    ) -> Optional[DealStack]:
        """
        Mark a deal stack as superseded by another negotiation.
        """
        with self._lock:
            stack = self.get_stack(stack_id)
            if not stack:
                return None

            now_iso = datetime.now().isoformat()
            prev_status = stack.status

            stack.stack_state = StackState.SEALED
            stack.seal_reason = SealReason.SUPERSEDED_NEGOTIATION
            stack.sealed_at = now_iso
            stack.updated_at = now_iso

            event = StackEvent(
                stack_id=stack.stack_id,
                event_type="NEGOTIATION_SUPERSEDED",
                previous_status=prev_status,
                new_status=stack.status,
                evidence=f"Superseded by stack {superseding_stack_id}: {reason}",
                created_at=now_iso,
            )
            stack.events.append(event)

            active_list = self._active_stacks.get(stack.chat_key, [])
            if stack in active_list:
                active_list.remove(stack)
                self._sealed_stacks.setdefault(stack.chat_key, []).append(stack)

            return stack

    def snapshot_batch_end(self, chat_key: Optional[str] = None) -> List[DealStack]:
        """
        Critical Batch-End Behavior:
        When a WhatsApp export upload ends:
        1. Snapshot all active stacks for extraction.
        2. Keep ongoing active negotiations as PENDING.
        3. Do NOT mark active negotiations as REJECTED or CONCLUDED.
        4. Preserve stack state so future messages can continue appending to them.
        5. Return copies of all stacks (active + sealed) for extraction and persistence.
        """
        with self._lock:
            all_stacks = self.get_all_stacks(chat_key)
            snapshot_copies = []
            for stack in all_stacks:
                # Deepcopy ensures extraction snapshots cannot mutate ongoing in-memory stacks
                stack_copy = copy.deepcopy(stack)
                snapshot_copies.append(stack_copy)
            return snapshot_copies

    # ----------------------------------------------------------------------
    # 5. STATE SERIALIZATION & RESTORATION
    # ----------------------------------------------------------------------

    def export_state(self) -> Dict[str, Any]:
        """Export full manager state for persistence across process boundaries."""
        with self._lock:
            return {
                "active_stacks": {
                    k: [s.model_dump() for s in v] for k, v in self._active_stacks.items()
                },
                "sealed_stacks": {
                    k: [s.model_dump() for s in v] for k, v in self._sealed_stacks.items()
                },
                "unresolved_messages": self._unresolved_messages,
                "noise_messages": self._noise_messages,
                "message_to_stack_map": self._message_to_stack_map,
                "processed_message_ids": list(self._processed_message_ids),
                "chat_processed_ids": {
                    k: list(v) for k, v in self._chat_processed_ids.items()
                },
            }

    def import_state(self, state_dict: Dict[str, Any]) -> None:
        """Restore manager state from a previously exported state dictionary."""
        with self._lock:
            self._active_stacks = {
                k: [DealStack.model_validate(s) for s in v]
                for k, v in state_dict.get("active_stacks", {}).items()
            }
            self._sealed_stacks = {
                k: [DealStack.model_validate(s) for s in v]
                for k, v in state_dict.get("sealed_stacks", {}).items()
            }
            self._unresolved_messages = state_dict.get("unresolved_messages", {})
            self._noise_messages = state_dict.get("noise_messages", {})
            self._message_to_stack_map = state_dict.get("message_to_stack_map", {})
            self._processed_message_ids = set(state_dict.get("processed_message_ids", []))
            raw_chat_proc = state_dict.get("chat_processed_ids", {})
            if isinstance(raw_chat_proc, dict):
                self._chat_processed_ids = {k: set(v) for k, v in raw_chat_proc.items()}
            else:
                self._chat_processed_ids = {}