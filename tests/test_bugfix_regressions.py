import asyncio
from datetime import datetime
import importlib.util
from pathlib import Path
import sqlite3
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from bond_trade_extractor import (
    app,
    bond_identification,
    bond_matching,
    bond_reference,
    config,
    db,
    deal_stack_manager,
    deal_stack_matcher,
    lifecycle,
    mysql_db,
    normalize,
    pipeline,
    privacy,
    storage,
)


def _message(
    msg_id: str,
    sender: str,
    text: str,
    timestamp: str = "2026-08-11T10:00:00",
    *,
    reply_to_message_id: str | None = None,
    is_own: bool = False,
) -> dict:
    return {
        "message_id": msg_id,
        "chat_id": "chat-1",
        "chat_key": "GROUP:Desk",
        "chat_name": "Desk",
        "chat_type": "GROUP",
        "sender": sender,
        "message_text": text,
        "timestamp": timestamp,
        "reply_to_message_id": reply_to_message_id,
        "is_own": is_own,
    }


def _sample_ref_index(tmp_path: Path) -> bond_reference.BondReferenceIndex:
    csv_path = tmp_path / "isin_details.csv"
    csv_path.write_text(
        "\n".join([
            "ISIN,NAME_OF_ISSUER,MATURITY_DATE,INTEREST_RATE,SECURITY_DESCRIPTION,CURRENCY",
            "INE04VS07438,Oxyzo Financial Services,2027-06-15,9.60%,9.60% Oxyzo Jun 2027,INR",
            "INE002K07011,Kerala Infrastructure Investment Fund Board,2029-05-15,8.50%,8.50% KIIFB May 2029,INR",
        ]),
        encoding="utf-8",
    )
    return bond_reference.BondReferenceIndex.load(csv_path)


def _sample_govt_index(tmp_path: Path) -> bond_reference.GovernmentSecuritiesReferenceIndex:
    csv_path = tmp_path / "govt.csv"
    csv_path.write_text(
        "\n".join([
            "isin,instrument_type,security_name,coupon,maturity_date",
            "IN0020230085,GS,7.18% GS 2033,7.18%,2033-08-14",
            "BAD000000001,SDL,Bad Row SDL,NOT_A_COUPON,2030-01-01",
            "IN0020200070,SDL,7.45% Maharashtra SDL 2033,7.45%,2033-05-10",
        ]),
        encoding="utf-8",
    )
    return bond_reference.GovernmentSecuritiesReferenceIndex.load(csv_path)


class ApiAndUiRegressionTests(unittest.TestCase):
    def test_deal_edit_request_accepts_only_three_business_statuses(self):
        for valid_status in ("PENDING", "CONCLUDED", "REJECTED"):
            req = app.DealEditRequest(status=valid_status)
            self.assertEqual(req.status, valid_status)
        for legacy_status in ("INITIATED", "NEGOTIATING", "CANCELLED", "UNCERTAIN", "DISCARDED"):
            with self.assertRaises(ValidationError):
                app.DealEditRequest(status=legacy_status)

    def test_patch_deal_preserves_user_status_and_recomputes_edited_fields(self):
        upload_id = "patch-regression"
        snippet = (
            "#1 [2026-08-11 10:00] Trader: Offering 9.60% Oxyzo Jun 27 5 Cr at 9.10%\n"
            "#2 [2026-08-11 10:02] Desk: Done"
        )
        msg_map = {"#1": "m1", "#2": "m2"}
        deal = {
            "deal_index": 0,
            "context_id": "ctx-1",
            "chat_key": "GROUP:Desk",
            "chat_name": "Desk",
            "chat_type": "GROUP",
            "message_ids": ["m1", "m2"],
            "message_indices": [0, 1],
            "message_number_map": msg_map,
            "snippet_text": snippet,
            "issuer_text": "Oxyzo Financial Services",
            "bond_identity_text": "9.60% Oxyzo Jun 27",
            "quantity_text": "5 Cr",
            "normalized_quantity": normalize.normalize_quantity("5 Cr"),
            "ytm": 9.10,
            "status": "PENDING",
            "stack_status_hint": "PENDING",
            "evidence": {"status": ["#2"]},
        }
        msg_with_dt = {
            **_message("m1", "Trader", "Offering 9.60% Oxyzo Jun 27 5 Cr at 9.10%"),
            "dt": datetime(2026, 8, 11, 10, 0),
        }
        app._store_upload_session(upload_id, {
            "upload_id": upload_id,
            "parsed_messages": [msg_with_dt],
            "parse_report": {},
            "extractions": [deal],
            "identification_results": [None],
            "review_state": {},
        })
        try:
            with TestClient(app.app) as client:
                resp = client.patch(
                    f"/deals/{upload_id}/0",
                    json={
                        "status": "CONCLUDED",
                        "quantity_text": "10 MM",
                        "maturity_text": "2029-05-15",
                        "settlement_text": "T+1",
                        "ytm": "8.45%",
                        "isin_text": None,
                    },
                )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "CONCLUDED")
            self.assertEqual(body["quantity_text"], "10 MM")
            self.assertEqual(body["normalized_quantity"]["unit"], "MM")
            self.assertEqual(body["normalized_quantity"]["amount_inr"], 10_000_000)
            self.assertEqual(body["maturity_date"], "2029-05-15")
            self.assertEqual(body["maturity_ym"], "2029-05")
            self.assertEqual(body["settlement_label"], "T1")
            self.assertEqual(body["ytm"], 8.45)
            self.assertIsNone(body["isin_text"])
            self.assertIsNone(body["partial_isin_text"])
        finally:
            with app._SESSION_LOCK:
                app.UPLOAD_SESSIONS.pop(upload_id, None)

    def test_load_sample_handles_utf16_and_index_html_binds_db_and_unassigned_fields(self):
        decoded = app._decode_uploaded_chat("11/08/2026, 10:00 - A: Hi".encode("utf-16-le"))
        self.assertIn("Hi", decoded)

        static_html = (Path(app.STATIC_DIR) / "index.html").read_text(encoding="utf-8")
        self.assertIn("r.buyer_text || r.buyer", static_html)
        self.assertIn("r.seller_text || r.seller", static_html)
        self.assertIn("r.price ?? r.final_price", static_html)
        self.assertIn("r.settlement_text || r.settlement_display", static_html)
        self.assertIn("unassigned_messages", static_html)

    def test_process_extraction_context_does_not_mutate_raw_model_deal(self):
        ctx = {
            "context_id": "c1",
            "chat_key": "GROUP:Desk",
            "chat_name": "Desk",
            "chat_type": "GROUP",
            "message_ids": ["m1"],
            "message_indices": [0],
            "message_number_map": {"#1": "m1"},
            "messages": [_message("m1", "Trader", "Offering 9.60% Oxyzo Jun 27 5 Cr")],
            "snippet_text": "#1 [2026-08-11 10:00] Trader: Offering 9.60% Oxyzo Jun 27 5 Cr",
            "privacy_map": {},
        }
        raw_deal = {"status": "PENDING", "bond_identity_text": "9.60% Oxyzo Jun 27"}
        with (
            patch.object(
                app.pipeline,
                "call_llm_extraction",
                return_value=({"deals": [raw_deal], "prompt_version": "v"}, {"total_tokens": 1}),
            ),
            patch.object(
                app.pipeline,
                "validate_extraction",
                return_value={"status": "PENDING", "bond_identity_text": "9.60% Oxyzo Jun 27"},
            ),
            patch.object(
                app.pipeline,
                "identify_extracted_bond",
                return_value=bond_matching.BondMatchResult(
                    status=bond_matching.BondMatchStatus.NO_MATCH,
                    identity_level="unknown",
                    matching_method="none",
                    attempted_methods=(),
                    explanation="none",
                    matched_reference=None,
                    candidate_references=(),
                    isin_status=None,
                    normalized_isin=None,
                    raw_issuer_text=None,
                    normalized_issuer_key=None,
                    source_evidence=(),
                    isin_source_evidence=(),
                ),
            ),
        ):
            result = asyncio.run(
                app._process_extraction_context(ctx, ctx["messages"], None, None, None)
            )
        self.assertFalse(result["failed"])
        self.assertNotIn("context_id", raw_deal)


class BondReferenceAndIdentificationTests(unittest.TestCase):
    def test_government_csv_skips_invalid_coupon_without_nameerror(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            govt = _sample_govt_index(Path(td))
            self.assertIsNotNone(govt.lookup_isin("IN0020230085"))
            self.assertEqual(len(govt.candidates_by_terms(bond_reference.Decimal("7.18"), 2033)), 1)

    def test_reviewer_selected_and_govt_isin_when_reference_index_none_or_missed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            govt = _sample_govt_index(tmp)
            corp = _sample_ref_index(tmp)

            reviewer_res = bond_matching.match_bond(
                bond_matching.BondMatchRequest(
                    trade_message_id="m1",
                    reviewer_isin="IN0020230085",
                    reviewer_selected_isin=True,
                ),
                reference_index=None,
                government_reference_index=govt,
            )
            self.assertEqual(reviewer_res.status, bond_matching.BondMatchStatus.PRIMARY_ISIN_MATCH)
            self.assertEqual(reviewer_res.normalized_isin, "IN0020230085")

            msg = _message("m1", "Trader", "Selling IN0020230085 5 Cr")
            isin_res = bond_identification.extract_isin_from_message(msg["message_text"], message_id="m1")
            valid_govt_with_none_corp = bond_matching.match_bond(
                bond_matching.BondMatchRequest(trade_message_id="m1", isin_result=isin_res),
                reference_index=None,
                government_reference_index=govt,
            )
            self.assertEqual(valid_govt_with_none_corp.status, bond_matching.BondMatchStatus.PRIMARY_ISIN_MATCH)

            valid_govt_missed_corp = bond_matching.match_bond(
                bond_matching.BondMatchRequest(trade_message_id="m1", isin_result=isin_res),
                reference_index=corp,
                government_reference_index=govt,
            )
            self.assertEqual(valid_govt_missed_corp.status, bond_matching.BondMatchStatus.PRIMARY_ISIN_MATCH)

    def test_coupon_after_instrument_and_issuer_alias_and_reviewer_secondary_match(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            govt = _sample_govt_index(tmp)
            corp = _sample_ref_index(tmp)

            sdl_msg = _message("m1", "Trader", "Offering GS 7.18% 2033 5 Cr")
            sdl_res = bond_identification.identify_extracted_deal(
                {
                    "bond_identity_text": "GS 7.18% 2033",
                    "evidence": {"bond_identity_text": ["#1"]},
                },
                [sdl_msg],
                {"#1": "m1"},
                corp,
                government_reference_index=govt,
            )
            self.assertEqual(sdl_res.status, bond_matching.BondMatchStatus.IDENTIFIED_BY_TERMS)
            self.assertEqual(str(sdl_res.coupon_rate), "7.18")
            self.assertEqual(sdl_res.maturity_year, 2033)

            kiifb_msg = _message("m2", "Trader", "Offering KIIFB 2029-05-15 8.50% 5 Cr")
            alias_deal = {
                "issuer_text": "Kerala Infrastructure Investment Fund Board",
                "maturity_text": "2029-05-15",
                "coupon_rate": 8.50,
                "bond_identity_text": "8.50% KIIFB May 2029",
                "evidence": {
                    "issuer_text": ["#1"],
                    "maturity_text": ["#1"],
                    "coupon_rate": ["#1"],
                },
            }
            alias_res = bond_identification.identify_extracted_deal(
                alias_deal,
                [kiifb_msg],
                {"#1": "m2"},
                corp,
            )
            self.assertEqual(alias_res.status, bond_matching.BondMatchStatus.SECONDARY_ISSUER_MATCH)
            self.assertTrue(db._link_authorized_by_evidence(alias_res, alias_res.matched_reference))

            typo_msg = _message("m3", "Trader", "Offering Oxyxo 2027 9.60%")
            edited_deal = {
                "issuer_text": "Oxyzo Financial Services",
                "maturity_text": "2027-06-15",
                "coupon_rate": 9.60,
                "user_edited_fields": ["issuer_text", "maturity_text"],
                "message_ids": ["m3"],
                "evidence": {"coupon_rate": ["#1"]},
            }
            edited_res = bond_identification.identify_extracted_deal(
                edited_deal,
                [typo_msg],
                {"#1": "m3"},
                corp,
            )
            self.assertEqual(edited_res.status, bond_matching.BondMatchStatus.SECONDARY_ISSUER_MATCH)
            self.assertTrue(edited_res.reviewer_edited_secondary)
            self.assertTrue(db._link_authorized_by_evidence(edited_res, edited_res.matched_reference))


class LifecycleAndDealStackTests(unittest.TestCase):
    def test_lifecycle_rejects_pass_and_keeps_question_acks_non_concluded(self):
        for rej in ("pass on your offer", "pass", "No sir", "no requirement"):
            ev = lifecycle.classify_message_lifecycle_event(rej)
            self.assertEqual(ev.event_type, lifecycle.LifecycleEventType.TRADE_REJECTED, msg=rej)

        ev_q = lifecycle.classify_message_lifecycle_event(
            "Yes 5Cr Maharashtra SDL 2029 price?",
            has_trade_terms=True,
        )
        self.assertNotEqual(ev_q.event_type, lifecycle.LifecycleEventType.DEAL_CONFIRMED)
        self.assertEqual(ev_q.event_type, lifecycle.LifecycleEventType.INQUIRY)

        ev_confirmed_q = lifecycle.classify_message_lifecycle_event("Done @ 9.10%?")
        self.assertNotEqual(ev_confirmed_q.event_type, lifecycle.LifecycleEventType.DEAL_CONFIRMED)

    def test_matcher_skips_coupon_and_instrument_as_issuer_and_routes_noise_first(self):
        feat_offer = deal_stack_matcher.extract_bond_features(
            _message("m1", "Trader", "10% offer")
        )
        self.assertIsNone(feat_offer.coupon_rate)
        self.assertEqual(feat_offer.yield_value, 10.0)

        feat_sdl = deal_stack_matcher.extract_bond_features(
            _message("m2", "Trader", "8.50% SDL 2033")
        )
        self.assertEqual(feat_sdl.instrument, "SDL")
        self.assertIsNone(feat_sdl.issuer)

        mgr = deal_stack_manager.DealStackManager()
        mgr.process_message(_message("m1", "Trader", "Selling Oxyzo 2027 5 Cr at 9.60%", "2026-08-11T10:00:00"))
        thanks_res = mgr.process_message(_message("m2", "Trader", "Thanks", "2026-08-11T10:01:00"))
        self.assertEqual(thanks_res.decision, deal_stack_manager.AssignmentDecision.NOISE_EXCLUDED)

    def test_unit_aware_quantity_and_signed_gap_and_multiline_propagation(self):
        self.assertTrue(deal_stack_matcher.quantities_match(5.0, "Cr", 500.0, "Lakhs"))
        self.assertTrue(deal_stack_matcher.quantities_match(5.0, "MM", 50.0, "Lakhs"))
        self.assertFalse(deal_stack_matcher.quantities_match(5.0, "Cr", 2.0, "Lakh"))

        mgr = deal_stack_manager.DealStackManager()
        r1 = mgr.process_message(_message("m1", "Trader", "Selling Oxyzo 2027 INE04VS07438 5 Cr @ 9.60%", "2026-08-11T10:00:00"))
        r2 = mgr.process_message(_message("m2", "Buyer", "Buying Oxyzo 2027 INE04VS07438 500 Lakhs @ 9.65%", "2026-08-11T10:05:00"))
        self.assertEqual(r2.assigned_stack_id, r1.assigned_stack_id)
        stack = mgr.get_stack(r1.assigned_stack_id)
        self.assertFalse(stack.terms.has_conflicting_terms)

        # Out-of-order message older by 10 hours must not seal active stack
        gap = deal_stack_matcher._stack_activity_gap_seconds("2026-08-11T00:00:00", stack)
        self.assertIsNotNone(gap)
        self.assertLess(gap, 0)
        mgr.process_message(_message("m0", "Other", "Hi", "2026-08-11T00:00:00"))
        self.assertEqual(stack.stack_state, deal_stack_matcher.StackState.ACTIVE)

        # Multiline header/footer propagation + idempotent reprocessing
        mgr2 = deal_stack_manager.DealStackManager()
        multiline = _message(
            "multi-1",
            "Trader",
            "Selling:\n9.60% Oxyzo June 2027 INE04VS07438\n8.90% Muthoot May 2028 INE414G07JF1\nSettlement T+1",
            "2026-08-11T11:00:00",
        )
        res_first = mgr2.process_message(multiline)
        res_second = mgr2.process_message(multiline)
        self.assertEqual(res_first.assigned_stack_id, res_second.assigned_stack_id)
        stacks = mgr2.get_all_stacks(chat_key="GROUP:Desk")
        self.assertEqual(len(stacks), 2)
        for st in stacks:
            self.assertEqual(st.terms.action, "SELL")
            self.assertEqual(st.terms.settlement, "T1")
            self.assertEqual(len(st.messages), 1)


class NormalizePipelineAndPrivacyTests(unittest.TestCase):
    def test_normalize_mm_and_near_isin_false_positives(self):
        mm = normalize.normalize_quantity("10 MM")
        self.assertEqual(mm["unit"], "MM")
        self.assertEqual(mm["amount_inr"], 10_000_000)

        mn = normalize.normalize_quantity("2.5 mn")
        self.assertEqual(mn["unit"], "MM")
        self.assertEqual(mn["amount_inr"], 2_500_000)

        self.assertIsNone(normalize.normalize_quantity("9.60% Oxyzo June 27 INE04VS07438"))
        qty_units = normalize.normalize_quantity("9.60% Oxyzo June 27 INE04VS07438 100")
        self.assertEqual(qty_units["value"], 100)
        self.assertEqual(qty_units["unit"], "Units")
        self.assertTrue(qty_units["units_assumed"])

    def test_parser_handles_txt_with_json_line_and_colonless_system_events(self):
        txt = "\n".join([
            "11/08/2026, 10:00 - Alice: Selling Oxyzo 5 Cr @ 9.60%",
            '11/08/2026, 10:01 - Bob: {"message": "note"}',
            "11/08/2026, 10:02 - Carol left",
            "11/08/2026, 10:03 - Messages and calls are end-to-end encrypted.",
        ])
        msgs = pipeline.parse_raw_chat_content(txt, chat_id="txt-sys")
        self.assertEqual(len(msgs), 4)
        self.assertIn('{"message": "note"}', msgs[1]["message_text"])
        self.assertTrue(msgs[2]["is_system"])
        self.assertTrue(msgs[3]["is_system"])

    def test_validation_isin_ytm_side_and_price_only_conclusion(self):
        snippet = (
            "#1 [2026-08-11 10:00] [OWN] Trader: Can take 9.60% Oxyzo June 2027 ine04vs-07438 5 Cr at price 99.50\n"
            "#2 [2026-08-11 10:01] Counterparty: Done"
        )
        # Coupon/year cannot validate hallucinated YTM
        hallucinated = pipeline.validate_extraction(
            {
                "bond_identity_text": "9.60% Oxyzo June 2027",
                "isin_text": "INE04VS07438",
                "ytm": 9.60,
                "quantity_text": "5 Cr",
                "owner_side": "BUY",
                "status": "CONCLUDED",
                "status_evidence": "#2",
                "evidence": {
                    "bond_identity_text": ["#1"],
                    "isin_text": ["#1"],
                    "ytm": ["#1"],
                    "quantity_text": ["#1"],
                    "owner_side": ["#1"],
                    "status": ["#2"],
                    "status_evidence": ["#2"],
                },
            },
            context_snippet=snippet,
        )
        self.assertIn("unsupported_ytm", hallucinated["warnings"])
        self.assertEqual(hallucinated["status"], "PENDING")

        # Price-only concluded deal with can-take owner cue succeeds
        price_only = pipeline.validate_extraction(
            {
                "bond_identity_text": "9.60% Oxyzo June 2027",
                "isin_text": "INE04VS07438",
                "price": 99.50,
                "quantity_text": "5 Cr",
                "owner_side": "BUY",
                "status": "CONCLUDED",
                "status_evidence": "#2",
                "evidence": {
                    "bond_identity_text": ["#1"],
                    "isin_text": ["#1"],
                    "price": ["#1"],
                    "quantity_text": ["#1"],
                    "owner_side": ["#1"],
                    "status": ["#2"],
                    "status_evidence": ["#2"],
                },
            },
            context_snippet=snippet,
        )
        self.assertEqual(price_only["status"], "CONCLUDED")
        self.assertEqual(price_only["missing_fields"], [])
        self.assertEqual(price_only["confidence"], 1.0)
        self.assertEqual(pipeline._speaker_trade_side("Looking for 5Cr"), "BUY")
        self.assertEqual(pipeline._speaker_trade_side("Buying 5Cr"), "BUY")
        self.assertEqual(pipeline._speaker_trade_side("Holding bid 9.10%"), "BUY")
        self.assertEqual(pipeline._speaker_trade_side("Selling 5Cr"), "SELL")

    def test_privacy_preserves_pvt_ltd_and_hyphenated_isin_but_masks_urls(self):
        masked_corp, _ = privacy.mask_pii("Offering ABC Pvt.Ltd 5 Cr and INE04VS-07438")
        self.assertIn("Pvt.Ltd", masked_corp)
        self.assertIn("INE04VS-07438", masked_corp)

        masked_url, _ = privacy.mask_pii("Visit example.com/trades for details")
        self.assertNotIn("example.com/trades", masked_url)


class StorageAndScriptTests(unittest.TestCase):
    def test_partial_store_then_remaining_deal_and_message_total_count(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path = str(tmp / "test_store.db")
            msgs = [
                _message(f"m{i}", "Trader", f"Msg {i}", f"2026-08-11T10:{i // 60:02d}:{i % 60:02d}")
                for i in range(505)
            ]
            d0 = {
                "deal_index": 0,
                "context_id": "ctx-a",
                "chat_key": "GROUP:Desk",
                "bond_identity_text": "9.60% Oxyzo Jun 27",
                "isin_text": "INE04VS07438",
                "quantity_text": "5 Cr",
                "ytm": 9.10,
                "status": "PENDING",
                "message_ids": ["m0"],
                "message_indices": [0],
                "message_number_map": {"#1": "m0"},
            }
            d1 = {
                "deal_index": 1,
                "context_id": "ctx-b",
                "chat_key": "GROUP:Desk",
                "bond_identity_text": "8.90% Muthoot May 28",
                "isin_text": "INE414G07JF1",
                "quantity_text": "3 Cr",
                "ytm": 8.95,
                "status": "PENDING",
                "message_ids": ["m0"],
                "message_indices": [0],
                "message_number_map": {"#1": "m0"},
            }
            r1 = db.persist_upload(db_path, "chat-1", msgs, [d0], source_hash="hash-1")
            self.assertFalse(r1["already_stored"])
            self.assertEqual(r1["transactions_inserted"], 1)

            r2 = db.persist_upload(db_path, "chat-1", msgs, [d1], source_hash="hash-1")
            self.assertFalse(r2["already_stored"])
            self.assertEqual(r2["transactions_inserted"], 1)

            r3 = db.persist_upload(db_path, "chat-1", msgs, [d0, d1], source_hash="hash-1")
            self.assertTrue(r3["already_stored"])

            fetched = db.fetch_database_data(db_path)
            self.assertEqual(len(fetched["messages"]), 500)
            self.assertEqual(fetched["counts"]["messages"], 505)
            self.assertEqual(fetched["counts"]["transactions"], 2)

            # Verify scripts/check_sql_data.py queries real tables cleanly
            script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_sql_data.py"
            spec = importlib.util.spec_from_file_location("check_sql_data", script_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            database_url = "sqlite:///" + Path(db_path).as_posix()
            with patch.object(mod.config, "DATABASE_URL", database_url):
                self.assertEqual(mod.main(), 0)

    def test_mysql_metadata_includes_secondary_indexes(self):
        tx_indexes = {idx.name for idx in mysql_db.transactions_table.indexes}
        tm_indexes = {idx.name for idx in mysql_db.transaction_messages_table.indexes}
        self.assertIn("idx_transactions_bond_id", tx_indexes)
        self.assertIn("idx_transaction_messages_message_id", tm_indexes)


if __name__ == "__main__":
    unittest.main()
