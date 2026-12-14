from datetime import datetime

from bond_trade_extractor.deal_stack_manager import DealStackManager
from bond_trade_extractor.deal_stack_matcher import extract_bond_features
from bond_trade_extractor.deal_stack_models import StackStatus


def test_quantity_only_accepts_units_and_keeps_latest():
    plain = extract_bond_features({
        "message_id": "q1",
        "sender": "A",
        "message_text": "7.25",
    })
    assert plain.quantity is None

    quoted = extract_bond_features({
        "message_id": "q2",
        "sender": "A",
        "message_text": "6.65% 2030",
    })
    assert quoted.quantity is None

    manager = DealStackManager()
    manager.process_message({
        "message_id": "q3",
        "chat_key": "CHAT:q",
        "sender": "A",
        "message_text": "Looking for 5 Cr GS 2030",
        "timestamp": "2026-12-12T10:00:00",
    }, chat_key="CHAT:q")
    manager.process_message({
        "message_id": "q4",
        "chat_key": "CHAT:q",
        "sender": "B",
        "message_text": "2 lakh works",
        "timestamp": "2026-12-12T10:01:00",
    }, chat_key="CHAT:q")
    stack = manager.get_all_stacks("CHAT:q")[0]
    assert stack.terms.quantity == 2.0
    assert len(stack.terms.quantity_history) >= 2


def test_bare_agreeing_decimal_is_yield_not_standalone_number():
    assert extract_bond_features({
        "message_id": "y1",
        "sender": "A",
        "message_text": "6.465 works",
    }).yield_value == 6.465
    assert extract_bond_features({
        "message_id": "y2",
        "sender": "A",
        "message_text": "8.29 final",
    }).yield_value == 8.29
    assert extract_bond_features({
        "message_id": "y3",
        "sender": "A",
        "message_text": "offer 7.25",
    }).yield_value == 7.25


def test_dynamic_issuer_and_invalid_isin_words():
    dynamic = extract_bond_features({
        "message_id": "i1",
        "sender": "A",
        "message_text": "7.25% Issuer Zeta 2031",
    })
    assert dynamic.issuer == "Zeta"

    invalid = extract_bond_features({
        "message_id": "i2",
        "sender": "A",
        "message_text": "TAKEPERSON26 WITHPERSON03",
    })
    assert invalid.isin is None


def test_private_chat_direction_parties_share_one_stack():
    manager = DealStackManager()
    manager.process_message({
        "message_id": "p1",
        "chat_key": "PRIVATE:p",
        "chat_type": "PRIVATE",
        "direction": "OUTGOING",
        "is_own": True,
        "sender": "Person 33",
        "message_text": "Offer 5Cr GS 2030 at 8.29",
        "timestamp": "2026-12-12T10:00:00",
    }, chat_key="PRIVATE:p")
    manager.process_message({
        "message_id": "p2",
        "chat_key": "PRIVATE:p",
        "chat_type": "PRIVATE",
        "direction": "INCOMING",
        "is_own": False,
        "sender": "Person 34",
        "message_text": "8.29 final",
        "timestamp": "2026-12-12T10:01:00",
    }, chat_key="PRIVATE:p")
    stacks = manager.get_all_stacks("PRIVATE:p")
    assert len(stacks) == 1
    assert {message.sender for message in stacks[0].messages} == {"ME", "Person 34"}


def test_multi_line_bond_message_creates_one_stack_per_line():
    manager = DealStackManager()
    manager.process_message({
        "message_id": "multi",
        "chat_key": "CHAT:multi",
        "sender": "A",
        "message_text": (
            "7.25% Issuer A 2030 5 Cr\n"
            "7.64% Issuer B 2031 2 Cr"
        ),
        "timestamp": "2026-12-12T10:00:00",
    }, chat_key="CHAT:multi")
    stacks = manager.get_all_stacks("CHAT:multi")
    assert len(stacks) == 2
    assert all("multi" in message.message_id for stack in stacks for message in stack.messages)
