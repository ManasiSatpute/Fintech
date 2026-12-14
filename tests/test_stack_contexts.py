from datetime import datetime

from bond_trade_extractor.stack_contexts import build_contexts_from_stacks


def _message(index, sender, text):
    timestamp = datetime(2026, 12, 12, 10, index)
    return {
        "message_id": f"message-{index}",
        "chat_key": "CHAT:test",
        "chat_name": "Synthetic",
        "chat_type": "GROUP",
        "sender": sender,
        "message_text": text,
        "dt": timestamp,
        "timestamp": timestamp.isoformat(),
    }


def test_interleaved_chat_builds_separate_stack_contexts():
    messages = [
        _message(0, "Person A", "Looking for 5Cr Maharashtra SDL 8.25% 2029"),
        _message(1, "Person C", "Looking for 2Cr GS 6.65% 2030"),
        _message(2, "Person B", "Maharashtra 8.29 final"),
        _message(3, "Person D", "GS 99.10 take"),
    ]
    contexts, unassigned = build_contexts_from_stacks(messages)
    assert len(contexts) >= 2
    snippets = [context["snippet_text"] for context in contexts]
    assert any("Maharashtra" in snippet for snippet in snippets)
    assert any("GS" in snippet for snippet in snippets)
    assert all(context["stack_id"] for context in contexts)
    assert all(context["message_number_map"] for context in contexts)


def test_unresolved_message_is_not_sent_in_a_snippet():
    messages = [
        _message(0, "Person A", "Selling 5Cr SDL 2028 @ 7.25"),
        _message(1, "Person C", "Buying 2Cr GS 2027 @ 7.25"),
        _message(2, "Unknown Trader", "7.20"),
    ]
    contexts, unassigned = build_contexts_from_stacks(messages)
    unresolved_text = " ".join(
        context["snippet_text"]
        for context in contexts
    )
    assert unassigned
    assert "7.20" not in unresolved_text
