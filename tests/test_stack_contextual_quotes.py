import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from bond_trade_extractor.deal_stack_manager import DealStackManager
from bond_trade_extractor.deal_stack_models import AssignmentDecision
from scripts.prototype.whatsapp_pipeline import (
    clean_messages,
    extract_changed_stacks,
    init_db,
    message_to_manager_payload,
    parse_whatsapp_export,
    persist_message_assignment,
    stack_to_text,
)


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "testFiles"


def test_parse_whatsapp_export_supports_jsonl(tmp_path):
    export_path = tmp_path / "real_chat.txt"
    export_path.write_text(
        "\n".join([
            json.dumps({
                "timestamp": "08/07/2026, 10:54:54 AM",
                "direction": "OUTGOING",
                "chat_type": "GROUP",
                "sender_name": "Vaibhav Kabra",
                "sender_number": "120363424450466973",
                "message": "Hi\n9.60% Oxyzo June 27\nINE04VS07438",
                "group_name": "INRBonds - ABC",
            }),
            json.dumps({
                "timestamp": "08/07/2026, 10:55:01 AM",
                "direction": "INCOMING",
                "chat_type": "GROUP",
                "sender_name": "Trader",
                "sender_number": "120363424450466973",
                "message": "done",
                "group_name": "INRBonds - ABC",
            }),
        ]),
        encoding="utf-8",
    )

    messages = parse_whatsapp_export(str(export_path), "CHAT:test")

    assert len(messages) == 2
    assert messages[0].sender == "Vaibhav Kabra"
    assert "INE04VS07438" in messages[0].text
    assert messages[1].text == "done"


def test_price_only_counterquote_routes_to_the_only_active_stack():
    manager = DealStackManager()
    chat_key = "CHAT:chat_multiple_deals.txt"
    messages = clean_messages(
        parse_whatsapp_export(
            str(FIXTURE_DIR / "chat_multiple_deals.txt"),
            chat_key,
        )
    )
    results = [
        (message, manager.process_message(message_to_manager_payload(message), chat_key))
        for message in messages
    ]

    counterquote = next(
        result
        for message, result in results
        if message.text == "I can sell at 6.80"
    )
    unresolved_messages = manager.get_unresolved_messages(chat_key)
    assert counterquote.decision == AssignmentDecision.ASSIGN_EXISTING
    assert all(
        result.decision != AssignmentDecision.UNRESOLVED
        for _, result in results
    )
    assert not unresolved_messages
    assert "single active stack" in counterquote.assignment_reason.casefold()
    assert "negotiation_continuity=0.20" in counterquote.assignment_reason
    assert "counterparty_continuity=0.15" in counterquote.assignment_reason
    assert "time_proximity=0.05" in counterquote.assignment_reason


def test_ambiguous_price_only_message_is_persisted_and_included_in_candidate_prompts(tmp_path):
    manager = DealStackManager()
    chat_key = "CHAT:two-active-price-only"
    manager.process_message({
        "message_id": "sdl-opening",
        "chat_key": chat_key,
        "sender": "Dealer A",
        "message_text": "Selling 5Cr SDL 2028 @ 7.25",
        "timestamp": "2026-11-03T10:00:00",
    })
    manager.process_message({
        "message_id": "gs-opening",
        "chat_key": chat_key,
        "sender": "Dealer C",
        "message_text": "Buying 2Cr GS 2027 @ 7.25",
        "timestamp": "2026-11-03T10:00:00",
    })

    db_path = str(tmp_path / "stack-context.sqlite3")
    init_db(db_path)
    initial_extraction = extract_changed_stacks(
        manager=manager,
        db_path=db_path,
        model="mock",
        use_mock=True,
        chat_key=chat_key,
    )
    assert initial_extraction["snapshots"] == 2

    result = manager.process_message({
        "message_id": "ambiguous-price",
        "chat_key": chat_key,
        "sender": "Unknown Trader",
        "message_text": "7.20",
        "timestamp": "2026-11-03T10:01:00",
    })

    candidate_ids = {candidate.stack_id for candidate in result.candidate_matches}
    assert result.decision == AssignmentDecision.UNRESOLVED
    assert len(candidate_ids) == 2
    assert all(candidate.total_score >= 0 for candidate in result.candidate_matches)
    scores = [candidate.total_score for candidate in result.candidate_matches]
    assert abs(scores[0] - scores[1]) < 0.15

    unresolved_record = manager.get_unresolved_messages(chat_key)[0]
    assert {
        candidate["stack_id"] for candidate in unresolved_record["candidate_matches"]
    } == candidate_ids
    assert all(
        isinstance(candidate["total_score"], (int, float))
        for candidate in unresolved_record["candidate_matches"]
    )

    persist_message_assignment(
        db_path=db_path,
        chat_key=chat_key,
        message_id=result.message_id,
        result=result,
        manager=manager,
    )
    with closing(sqlite3.connect(db_path)) as conn:
        payload_json = conn.execute(
            "SELECT payload_json FROM pipeline_assignments WHERE message_id = ?",
            (result.message_id,),
        ).fetchone()[0]
    persisted_assignment = json.loads(payload_json)
    assert {
        candidate["stack_id"] for candidate in persisted_assignment["candidate_matches"]
    } == candidate_ids
    assert all(
        isinstance(candidate["total_score"], (int, float))
        for candidate in persisted_assignment["candidate_matches"]
    )

    extraction_result = extract_changed_stacks(
        manager=manager,
        db_path=db_path,
        model="mock",
        use_mock=True,
        chat_key=chat_key,
    )
    assert extraction_result["snapshots"] == 2
    assert extraction_result["unchanged_skipped"] == 0
    with closing(sqlite3.connect(db_path)) as conn:
        prompt_rows = conn.execute(
            "SELECT stack_id, source_text FROM pipeline_extractions"
        ).fetchall()
    assert {stack_id for stack_id, _ in prompt_rows} == candidate_ids
    for stack_id, source_text in prompt_rows:
        assert re.search(r"#\d+\s+\[\d{4}-", source_text)
        assert "7.20" in source_text
        assert "Unknown Trader" in source_text

    chosen_stack_id = next(iter(candidate_ids))
    manager.resolve_unresolved_message(
        message_id=result.message_id,
        chat_key=chat_key,
        target_stack_id=chosen_stack_id,
    )
    assert not manager.get_unresolved_messages(chat_key)
    other_stack = next(
        stack for stack in manager.get_all_stacks(chat_key)
        if stack.stack_id != chosen_stack_id
    )
    source_text, _ = stack_to_text(
        other_stack,
        unresolved_messages=manager.get_unresolved_messages(chat_key),
    )
    assert "[unresolved, candidate stacks:" not in source_text
