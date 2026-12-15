import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from bond_trade_extractor import app, pipeline, storage
from bond_trade_extractor.deal_stack_manager import DealStackManager
from bond_trade_extractor.deal_stack_models import AssignmentDecision, StackStatus
from bond_trade_extractor.stack_contexts import build_contexts_from_stacks


CHAT_ALL_FIELDS_PATH = (
    Path(__file__).resolve().parents[1] / "testFiles" / "chat_all_fields.txt"
)


def _wait_for_extract_result(client: TestClient, upload_id: str) -> dict:
    for _ in range(200):
        progress = client.get(f"/extract/{upload_id}/progress").json()
        if progress["state"] == "done":
            return progress["result"]
        if progress["state"] in {"failed", "cancelled"}:
            raise AssertionError(f"Extraction job ended with {progress}")
        time.sleep(0.02)
    raise AssertionError("Extraction job did not complete in time")


class ChatAllFieldsRegressionTests(unittest.TestCase):
    def setUp(self):
        app.UPLOAD_SESSIONS.clear()
        self.raw_chat = CHAT_ALL_FIELDS_PATH.read_text(encoding="utf-8")
        self.parsed_messages, self.parse_report = pipeline.parse_raw_chat_content(
            self.raw_chat,
            chat_id="CHAT:all_fields",
            return_report=True,
        )

    def _run_stack_manager(self):
        manager = DealStackManager()
        chat_keys = set()
        records = []
        for idx, message in enumerate(self.parsed_messages):
            ck = str(message.get("chat_key") or "default")
            chat_keys.add(ck)
            records.append(
                manager.process_message(
                    {
                        **message,
                        "chat_key": ck,
                        "message_id": message.get("message_id") or f"message-{idx}",
                        "sender": message.get("sender") or "SYSTEM",
                        "message_text": message.get("message_text") or "",
                        "timestamp": (
                            message["dt"].isoformat()
                            if hasattr(message.get("dt"), "isoformat")
                            else str(message.get("timestamp") or "")
                        ),
                    },
                    chat_key=ck,
                )
            )
        all_stacks = []
        for ck in sorted(chat_keys):
            manager.snapshot_batch_end(chat_key=ck)
            all_stacks.extend(manager.get_all_stacks(ck))
        contexts, unassigned = build_contexts_from_stacks(self.parsed_messages)
        return manager, all_stacks, records, contexts, unassigned

    def _line_numbers_by_substring(self, context_dict: dict) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for line in context_dict["snippet_text"].splitlines():
            if not line.startswith("#"):
                continue
            ref = line.split(" ", 1)[0]
            mapping[line] = ref
        return mapping

    def test_1_and_6_exact_29_messages_produce_one_stack_and_assign_all_four_messages(self):
        manager, stacks, records, contexts, unassigned = self._run_stack_manager()

        self.assertEqual(len(self.parsed_messages), 29)
        self.assertEqual(len(stacks), 1)
        self.assertEqual(len(contexts), 1)
        self.assertEqual(unassigned, [])
        self.assertEqual(manager.get_unresolved_messages(), [])

        canonical_stack = stacks[0]
        self.assertEqual(canonical_stack.status, StackStatus.CONCLUDED)
        self.assertFalse(canonical_stack.terms.has_conflicting_terms)
        self.assertEqual(contexts[0]["stack_status_hint"], "CONCLUDED")

        # Scenario 6: all 4 previously unassigned messages must map to the canonical stack
        target_snippets = [
            "Maturity 15/06/2029, correct?",
            "Yes, maturity 15/06/2029",
            "Settlement T+1, 12/08/2026",
            "Noted, settlement 12/08/2026",
        ]
        records_by_text = {
            msg["message_text"]: rec
            for msg, rec in zip(self.parsed_messages, records)
        }
        canonical_msg_ids = {m.message_id for m in canonical_stack.messages}
        context_msg_ids = set(contexts[0]["message_ids"])
        for text in target_snippets:
            rec = records_by_text[text]
            self.assertEqual(rec.decision, AssignmentDecision.ASSIGN_EXISTING)
            self.assertEqual(rec.assigned_stack_id, canonical_stack.stack_id)
            self.assertIn(rec.message_id, canonical_msg_ids)
            self.assertIn(rec.message_id, context_msg_ids)

        # Verify extracted stack terms too
        self.assertEqual(canonical_stack.terms.buyer, "Person 02")
        self.assertEqual(canonical_stack.terms.seller, "Person 16")
        self.assertEqual(canonical_stack.terms.coupon_rate, 8.25)
        self.assertEqual(canonical_stack.terms.maturity, "2029-06-15")
        self.assertEqual(canonical_stack.terms.price, 8.29)
        self.assertEqual(canonical_stack.terms.yield_value, 8.19)
        self.assertEqual(canonical_stack.terms.settlement_date, "2026-08-12")
        self.assertEqual(canonical_stack.terms.quantity, 3.0)

    def test_2_to_8_end_to_end_pipeline_fixes_duplicate_and_swapped_ytm(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "e2e_regression.sqlite"
            db_url = "sqlite:///" + db_path.as_posix()

            with (
                patch.object(app.config, "DATABASE_URL", db_url),
                patch.object(app.config, "USE_DEAL_STACKS", True),
                patch.object(app.config, "MAX_CONTEXTS", None),
                patch.object(app.config, "GOVT_SECURITIES_CSV", None),
                patch.object(app, "get_bond_reference_index", return_value=None),
                TestClient(app.app) as client,
            ):
                app.storage.init_db()
                upload_resp = client.post(
                    "/upload",
                    files={"file": ("chat_all_fields.txt", self.raw_chat.encode("utf-8"), "text/plain")},
                )
                self.assertEqual(upload_resp.status_code, 200, upload_resp.text)
                upload_id = upload_resp.json()["upload_id"]

                session = app._get_upload_session(upload_id)
                contexts, unassigned = build_contexts_from_stacks(
                    session["parsed_messages"]
                )
                self.assertEqual(len(contexts), 1)
                self.assertEqual(unassigned, [])
                lines_map = self._line_numbers_by_substring(contexts[0])

                def find_ref(fragment: str) -> str:
                    for line, ref in lines_map.items():
                        if fragment in line:
                            return ref
                    raise AssertionError(f"Missing fragment in snippet: {fragment}")

                # Simulate the exact broken LLM split behavior:
                # 1) Partial CONCLUDED deal with price 8.29 erroneously copied to YTM
                # 2) Partial PENDING deal with explicit YTM 8.19%, maturity, settlement
                broken_llm_output = {
                    "deals": [
                        {
                            "bond_identity_text": "Maharashtra SDL 8.25% 2029",
                            "issuer_text": "Maharashtra SDL",
                            "coupon_rate": 8.25,
                            "maturity_text": "2029",
                            "quantity_text": "3Cr",
                            "ytm": 8.29,
                            "price": None,
                            "buyer_text": "Person 02",
                            "seller_text": "Person 16",
                            "owner_side": "UNKNOWN",
                            "status": "CONCLUDED",
                            "status_evidence": find_ref("Okay, done at 8.29"),
                            "evidence": {
                                "bond_identity_text": [find_ref("Need 3Cr of Maharashtra SDL")],
                                "issuer_text": [find_ref("Need 3Cr of Maharashtra SDL")],
                                "coupon_rate": [find_ref("Need 3Cr of Maharashtra SDL")],
                                "maturity_text": [find_ref("Need 3Cr of Maharashtra SDL")],
                                "quantity_text": [find_ref("Need 3Cr of Maharashtra SDL")],
                                "ytm": [find_ref("Okay, done at 8.29")],
                                "buyer_text": [find_ref("Yes, buyer is Person 02")],
                                "seller_text": [find_ref("Seller is Person 16")],
                                "owner_side": [find_ref("Owner side not set yet")],
                                "status": [find_ref("Okay, done at 8.29")],
                                "status_evidence": [find_ref("Okay, done at 8.29")],
                            },
                        },
                        {
                            "bond_identity_text": "Maharashtra SDL 8.25% 2029",
                            "issuer_text": "Maharashtra SDL",
                            "coupon_rate": 8.25,
                            "maturity_text": "15/06/2029",
                            "quantity_text": "3Cr",
                            "price": 8.29,
                            "ytm": 8.19,
                            "settlement_text": "T+1, 12/08/2026",
                            "buyer_text": "Person 02",
                            "seller_text": "Person 16",
                            "owner_side": "UNKNOWN",
                            "status": "PENDING",
                            "evidence": {
                                "bond_identity_text": [find_ref("Confirming 3Cr Maharashtra SDL")],
                                "issuer_text": [find_ref("Confirming 3Cr Maharashtra SDL")],
                                "coupon_rate": [find_ref("Coupon 8.25%, quantity 3Cr, price 8.29")],
                                "maturity_text": [find_ref("Yes, maturity 15/06/2029")],
                                "quantity_text": [find_ref("Coupon 8.25%, quantity 3Cr, price 8.29")],
                                "price": [find_ref("Coupon 8.25%, quantity 3Cr, price 8.29")],
                                "ytm": [find_ref("Correct. YTM approximately 8.19%")],
                                "settlement_text": [find_ref("Settlement T+1, 12/08/2026")],
                                "buyer_text": [find_ref("Yes, buyer is Person 02")],
                                "seller_text": [find_ref("Seller is Person 16")],
                                "owner_side": [find_ref("Owner side not set yet")],
                                "status": [find_ref("Deal initiated")],
                            },
                        },
                    ],
                    "prompt_version": "test-regression",
                }

                with patch.object(
                    app.pipeline,
                    "call_llm_extraction",
                    return_value=(
                        broken_llm_output,
                        {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                    ),
                ):
                    start = client.post(f"/extract/{upload_id}")
                    self.assertEqual(start.status_code, 200)
                    report = _wait_for_extract_result(client, upload_id)

                # Consolidated into exactly 1 deal
                self.assertEqual(len(report["extractions"]), 1)
                deal = report["extractions"][0]

                self.assertEqual(deal["status"], "CONCLUDED")
                self.assertEqual(deal["buyer_text"], "Person 02")
                self.assertEqual(deal["seller_text"], "Person 16")
                self.assertEqual(deal["quantity_text"], "3Cr")
                self.assertEqual(deal["price"], 8.29)
                self.assertEqual(deal["ytm"], 8.19)
                self.assertTrue(deal["ytm_is_approximate"])
                self.assertEqual(deal["coupon_rate"], 8.25)
                self.assertEqual(deal["maturity_text"], "15/06/2029")
                self.assertEqual(deal["maturity_date"], "2029-06-15")
                self.assertEqual(deal["settlement_text"], "T+1, 12/08/2026")
                self.assertEqual(deal["settlement_date"], "2026-08-12")
                self.assertEqual(deal["owner_side"], "UNKNOWN")
                self.assertIsNone(deal["isin_text"])
                self.assertEqual(deal["identification"]["status"], "identified_by_terms")

                # Review reasons: only ISIN and owner side, no duplicates, none for resolved fields
                self.assertTrue(deal["needs_review"])
                self.assertEqual(
                    deal["review_reasons"],
                    [
                        "Missing ISIN (bond identification pending)",
                        "Missing owner side (unresolved)",
                    ],
                )
                joined_reasons = " ".join(deal["review_reasons"]).lower()
                for resolved_term in ("buyer", "seller", "price", "ytm", "maturity", "settlement"):
                    self.assertNotIn(resolved_term, joined_reasons)

                # Resolving ISIN + owner side via PATCH clears both review items cleanly
                patch_resp = client.patch(
                    f"/deals/{upload_id}/0",
                    json={
                        "isin_text": "INE04VS07438",
                        "owner_side": "BUY",
                    },
                )
                self.assertEqual(patch_resp.status_code, 200, patch_resp.text)
                patched = patch_resp.json()
                self.assertEqual(patched["review_reasons"], [])
                self.assertFalse(patched["needs_review"])

                # Scenario 9: Store once -> 1 row in SQLite; store again -> idempotent (no duplicate)
                store_1 = client.post(f"/store/{upload_id}", json={"verified_indices": [0]})
                self.assertEqual(store_1.status_code, 200, store_1.text)
                self.assertEqual(store_1.json()["transactions_inserted"], 1)

                conn = sqlite3.connect(db_path)
                try:
                    tx_count_after_first = conn.execute(
                        "SELECT COUNT(*) FROM transactions"
                    ).fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(tx_count_after_first, 1)

                # Reprocessing the exact same raw conversation + storing again
                upload_resp_2 = client.post(
                    "/upload",
                    files={"file": ("chat_all_fields.txt", self.raw_chat.encode("utf-8"), "text/plain")},
                )
                self.assertEqual(upload_resp_2.status_code, 200)
                upload_id_2 = upload_resp_2.json()["upload_id"]
                with patch.object(
                    app.pipeline,
                    "call_llm_extraction",
                    return_value=(
                        broken_llm_output,
                        {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                    ),
                ):
                    client.post(f"/extract/{upload_id_2}")
                    report_2 = _wait_for_extract_result(client, upload_id_2)
                self.assertEqual(len(report_2["extractions"]), 1)

                client.patch(f"/deals/{upload_id_2}/0", json={"status": "CONCLUDED"})
                store_2 = client.post(f"/store/{upload_id_2}", json={"verified_indices": [0]})
                self.assertEqual(store_2.status_code, 200, store_2.text)

                conn = sqlite3.connect(db_path)
                try:
                    tx_count_after_second = conn.execute(
                        "SELECT COUNT(*) FROM transactions"
                    ).fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(tx_count_after_second, 1)

                # Direct single-deal validation test: if LLM puts 8.29 in ytm and omits price
                single_swapped = pipeline.validate_extraction(
                    {
                        "bond_identity_text": "Maharashtra SDL 8.25% 2029",
                        "issuer_text": "Maharashtra SDL",
                        "coupon_rate": 8.25,
                        "maturity_text": "15/06/2029",
                        "quantity_text": "3Cr",
                        "ytm": 8.29,
                        "price": None,
                        "settlement_text": "T+1, 12/08/2026",
                        "buyer_text": "Person 02",
                        "seller_text": "Person 16",
                        "owner_side": "UNKNOWN",
                        "status": "CONCLUDED",
                        "status_evidence": find_ref("Okay, done at 8.29"),
                        "evidence": {
                            "bond_identity_text": [find_ref("Need 3Cr of Maharashtra SDL")],
                            "issuer_text": [find_ref("Need 3Cr of Maharashtra SDL")],
                            "coupon_rate": [find_ref("Need 3Cr of Maharashtra SDL")],
                            "maturity_text": [find_ref("Yes, maturity 15/06/2029")],
                            "quantity_text": [find_ref("Need 3Cr of Maharashtra SDL")],
                            "ytm": [find_ref("Okay, done at 8.29")],
                            "settlement_text": [find_ref("Settlement T+1, 12/08/2026")],
                            "buyer_text": [find_ref("Yes, buyer is Person 02")],
                            "seller_text": [find_ref("Seller is Person 16")],
                            "owner_side": [find_ref("Owner side not set yet")],
                            "status": [find_ref("Okay, done at 8.29")],
                            "status_evidence": [find_ref("Okay, done at 8.29")],
                        },
                    },
                    context_snippet=contexts[0]["snippet_text"],
                    message_datetime=session["parsed_messages"][-1]["dt"],
                    stack_status_hint=contexts[0]["stack_status_hint"],
                    stack_events=contexts[0]["stack_events"],
                    message_number_map=contexts[0]["message_number_map"],
                )
                self.assertIn("ytm_inferred_from_price_cleared", single_swapped["warnings"])
                self.assertEqual(single_swapped["price"], 8.29)
                self.assertEqual(single_swapped["ytm"], 8.19)
                self.assertTrue(single_swapped["ytm_is_approximate"])

                # Cross-context consolidation: two contexts for same deal merge cleanly into 1
                split_ctx_deals = [
                    {
                        **single_swapped,
                        "maturity_text": "2029",
                        "maturity_date": None,
                        "maturity_ym": None,
                        "ytm": None,
                        "settlement_text": None,
                        "settlement_date": None,
                        "source_context_id": "ctx-part-1",
                        "source_stack_id": None,
                    },
                    {
                        "bond_identity_text": "Maharashtra SDL 8.25% 2029",
                        "issuer_text": "Maharashtra SDL",
                        "coupon_rate": 8.25,
                        "maturity_text": "15/06/2029",
                        "maturity_date": "2029-06-15",
                        "maturity_ym": "2029-06",
                        "quantity_text": "3Cr",
                        "normalized_quantity": 30000000.0,
                        "price": 8.29,
                        "ytm": 8.19,
                        "ytm_is_approximate": True,
                        "settlement_text": "T+1, 12/08/2026",
                        "settlement_date": "2026-08-12",
                        "buyer_text": "Person 02",
                        "seller_text": "Person 16",
                        "owner_side": "UNKNOWN",
                        "status": "PENDING",
                        "source_context_id": "ctx-part-2",
                        "source_stack_id": None,
                    },
                ]
                merged_cross_ctx = pipeline.consolidate_extracted_deals(split_ctx_deals)
                self.assertEqual(len(merged_cross_ctx), 1)
                self.assertEqual(merged_cross_ctx[0]["status"], "CONCLUDED")
                self.assertEqual(merged_cross_ctx[0]["price"], 8.29)
                self.assertEqual(merged_cross_ctx[0]["ytm"], 8.19)
                self.assertEqual(merged_cross_ctx[0]["maturity_date"], "2029-06-15")
                self.assertEqual(merged_cross_ctx[0]["settlement_date"], "2026-08-12")

    def test_10_distinct_deals_same_instrument_and_counterparties_are_not_merged(self):
        two_deals_chat = (
            "[11/08/26, 10:00:00 AM] Person 02: Need 3Cr of Maharashtra SDL 8.25% 2029\n"
            "[11/08/26, 10:01:00 AM] Person 16: Can offer at price 8.29\n"
            "[11/08/26, 10:02:00 AM] Person 02: Done at 8.29\n"
            "[11/08/26, 10:20:00 AM] Person 02: Also need 5Cr of Maharashtra SDL 8.10% 2034\n"
            "[11/08/26, 10:21:00 AM] Person 16: Offer at YTM 8.15%\n"
            "[11/08/26, 10:22:00 AM] Person 02: Okay done at 8.15%\n"
        )
        msgs = pipeline.parse_raw_chat_content(two_deals_chat)
        manager = DealStackManager()
        for idx, message in enumerate(msgs):
            manager.process_message(
                {
                    **message,
                    "chat_key": str(message.get("chat_key") or "default"),
                    "message_id": message.get("message_id") or f"two-{idx}",
                    "timestamp": message["dt"].isoformat(),
                },
                chat_key=str(message.get("chat_key") or "default"),
            )
        ck = str(msgs[0].get("chat_key") or "default")
        manager.snapshot_batch_end(chat_key=ck)
        self.assertEqual(len(manager.get_all_stacks(ck)), 2)

        deal_a = {
            "bond_identity_text": "Maharashtra SDL 8.25% 2029",
            "issuer_text": "Maharashtra SDL",
            "coupon_rate": 8.25,
            "maturity_text": "15/06/2029",
            "maturity_date": "2029-06-15",
            "quantity_text": "3Cr",
            "normalized_quantity": 30000000.0,
            "price": 8.29,
            "buyer_text": "Person 02",
            "seller_text": "Person 16",
            "status": "CONCLUDED",
            "source_context_id": "ctx-a",
        }
        deal_b_same_bond_diff_qty_price = {
            "bond_identity_text": "Maharashtra SDL 8.25% 2029",
            "issuer_text": "Maharashtra SDL",
            "coupon_rate": 8.25,
            "maturity_text": "15/06/2029",
            "maturity_date": "2029-06-15",
            "quantity_text": "5Cr",
            "normalized_quantity": 50000000.0,
            "price": 8.35,
            "buyer_text": "Person 02",
            "seller_text": "Person 16",
            "status": "CONCLUDED",
            "source_context_id": "ctx-b",
        }
        consolidated = pipeline.consolidate_extracted_deals(
            [deal_a, deal_b_same_bond_diff_qty_price]
        )
        self.assertEqual(len(consolidated), 2)

    def test_11_deal_status_lifecycle_transitions_and_initiation_vs_settlement(self):
        # Lifecycle stays PENDING on quotes, moves to CONCLUDED on confirmation,
        # and does not create a new stack or mark settled on initiation/settlement notes.
        msgs = [
            {
                "message_id": "s1",
                "chat_key": "CHAT:lifecycle",
                "sender": "Person 02",
                "message_text": "Need 3Cr of Maharashtra SDL 8.25% 2029",
                "timestamp": "2026-08-11T10:00:00",
            },
            {
                "message_id": "s2",
                "chat_key": "CHAT:lifecycle",
                "sender": "Person 16",
                "message_text": "Can offer at price 8.29",
                "timestamp": "2026-08-11T10:01:00",
            },
            {
                "message_id": "s3",
                "chat_key": "CHAT:lifecycle",
                "sender": "Person 02",
                "message_text": "Okay, done at 8.29",
                "timestamp": "2026-08-11T10:02:00",
            },
            {
                "message_id": "s4",
                "chat_key": "CHAT:lifecycle",
                "sender": "Person 02",
                "message_text": "Settlement T+1, 12/08/2026",
                "timestamp": "2026-08-11T10:03:00",
            },
            {
                "message_id": "s5",
                "chat_key": "CHAT:lifecycle",
                "sender": "Person 02",
                "message_text": "Please initiate the deal",
                "timestamp": "2026-08-11T10:04:00",
            },
            {
                "message_id": "s6",
                "chat_key": "CHAT:lifecycle",
                "sender": "Person 16",
                "message_text": "Deal initiated",
                "timestamp": "2026-08-11T10:05:00",
            },
        ]
        manager = DealStackManager()
        r1 = manager.process_message(msgs[0])
        self.assertEqual(r1.decision, AssignmentDecision.NEW_STACK)
        stack_id = r1.assigned_stack_id
        self.assertEqual(manager.get_stack(stack_id).status, StackStatus.PENDING)

        manager.process_message(msgs[1])
        self.assertEqual(manager.get_stack(stack_id).status, StackStatus.PENDING)

        manager.process_message(msgs[2])
        self.assertEqual(manager.get_stack(stack_id).status, StackStatus.CONCLUDED)

        r4 = manager.process_message(msgs[3])
        r5 = manager.process_message(msgs[4])
        r6 = manager.process_message(msgs[5])
        self.assertEqual(r4.assigned_stack_id, stack_id)
        self.assertEqual(r5.assigned_stack_id, stack_id)
        self.assertEqual(r6.assigned_stack_id, stack_id)
        self.assertEqual(len(manager.get_all_stacks("CHAT:lifecycle")), 1)
        self.assertEqual(manager.get_stack(stack_id).status, StackStatus.CONCLUDED)

        # Rejected deals never merge with concluded deals in consolidation
        rejected_deal = {
            "bond_identity_text": "Maharashtra SDL 8.25% 2029",
            "quantity_text": "3Cr",
            "normalized_quantity": 30000000.0,
            "status": "REJECTED",
            "source_context_id": "ctx-rej",
        }
        concluded_deal = {
            "bond_identity_text": "Maharashtra SDL 8.25% 2029",
            "quantity_text": "3Cr",
            "normalized_quantity": 30000000.0,
            "price": 8.29,
            "status": "CONCLUDED",
            "source_context_id": "ctx-conc",
        }
        self.assertEqual(
            len(pipeline.consolidate_extracted_deals([concluded_deal, rejected_deal])),
            2,
        )


if __name__ == "__main__":
    unittest.main()
