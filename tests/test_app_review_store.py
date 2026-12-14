import unittest
import sqlite3
import tempfile
from datetime import datetime
from unittest.mock import patch
from pathlib import Path

from fastapi.testclient import TestClient

from bond_trade_extractor import app
from bond_trade_extractor.bond_matching import BondMatchResult, BondMatchStatus


def match_result(status=BondMatchStatus.NO_MATCH):
    return BondMatchResult(
        status=status,
        identity_level="none",
        matching_method="none",
        attempted_methods=(),
        explanation="synthetic result",
        matched_reference=None,
        candidate_references=(),
        isin_status=None,
        normalized_isin=None,
        raw_issuer_text=None,
        normalized_issuer_key=None,
        source_evidence=(),
        isin_source_evidence=(),
    )


def extraction(index, **fields):
    return {
        "deal_index": index,
        "status": "PENDING",
        "issuer_text": "Original issuer",
        "price": 98.5,
        "message_ids": [f"message-{index}"],
        "message_number_map": {"#1": f"message-{index}"},
        "snippet_text": "#1 [10:00:00] Sender: Synthetic trade",
        "evidence": {"issuer_text": ["#1"]},
        "extraction_failed": False,
        **fields,
    }


class AppReviewStoreTests(unittest.TestCase):
    def setUp(self):
        app.UPLOAD_SESSIONS.clear()
        self.client = TestClient(app.app)

    def tearDown(self):
        self.client.close()
        app.UPLOAD_SESSIONS.clear()

    def store_session(self, deals=None, states=None):
        deals = deals or [extraction(0)]
        app._store_upload_session("review-upload", {
            "upload_id": "review-upload",
            "parsed_messages": [],
            "extractions": deals,
            "identification_results": [
                None if deal.get("extraction_failed") else match_result()
                for deal in deals
            ],
            "review_state": states or {},
            "context_message_maps": {},
        })

    def test_patch_rejects_unknown_fields_and_reidentifies_at_same_index(self):
        original_match = match_result()
        replacement_match = match_result(BondMatchStatus.PRIMARY_ISIN_MATCH)
        deals = [extraction(0), extraction(1)]
        self.store_session(deals)
        session = app.UPLOAD_SESSIONS["review-upload"]
        session["identification_results"][0] = original_match
        session["identification_results"][1] = original_match

        rejected = self.client.patch(
            "/deals/review-upload/1",
            json={"price": 99.25, "unknown_field": "not allowed"},
        )
        self.assertEqual(rejected.status_code, 422)

        with (
            patch.object(
                app.pipeline,
                "validate_extraction",
                side_effect=lambda deal, **kwargs: {
                    **deal,
                    "needs_review": False,
                    "normalized_quantity": None,
                    "maturity_date": None,
                    "maturity_ym": None,
                },
            ) as validate,
            patch.object(app, "get_bond_reference_index", return_value=None),
            patch.object(
                app.pipeline,
                "identify_extracted_bond",
                return_value=replacement_match,
            ) as identify,
        ):
            response = self.client.patch(
                "/deals/review-upload/1",
                json={"issuer_text": "Edited issuer", "price": 99.25},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["issuer_text"], "Edited issuer")
        self.assertEqual(response.json()["price"], 99.25)
        self.assertEqual(
            response.json()["identification"]["status"],
            "primary_isin_match",
        )
        self.assertEqual(validate.call_args.args[0]["issuer_text"], "Edited issuer")
        identify.assert_called_once()
        self.assertIs(
            session["identification_results"][0],
            original_match,
        )
        self.assertIs(
            session["identification_results"][1],
            replacement_match,
        )
        self.assertEqual(session["review_state"][1], "reviewed")

    def test_patch_rejects_failed_deals(self):
        self.store_session([extraction(0, extraction_failed=True)])
        response = self.client.patch(
            "/deals/review-upload/0",
            json={"price": 99.0},
        )
        self.assertEqual(response.status_code, 409)

    def test_owner_side_edit_preserves_other_deal_fields(self):
        deal = extraction(
            0,
            maturity_text="15/06/2029",
            coupon_rate=8.25,
            quantity_text="3Cr",
            ytm=8.19,
            issuer_text="Maharashtra",
        )
        self.store_session([deal])
        with (
            patch.object(app.pipeline, "validate_extraction", side_effect=lambda candidate, **kwargs: dict(candidate)),
            patch.object(app.pipeline, "identify_extracted_bond") as identify,
        ):
            response = self.client.patch(
                "/deals/review-upload/0",
                json={"owner_side": "SELL"},
            )
        self.assertEqual(response.status_code, 200)
        saved = response.json()
        self.assertEqual(saved["owner_side"], "SELL")
        self.assertEqual(saved["issuer_text"], "Maharashtra")
        self.assertEqual(saved["maturity_text"], "15/06/2029")
        self.assertEqual(saved["coupon_rate"], 8.25)
        self.assertEqual(saved["quantity_text"], "3Cr")
        self.assertEqual(saved["ytm"], 8.19)
        identify.assert_not_called()

    def test_isin_candidate_edit_is_authoritative_and_reidentifies(self):
        self.store_session([extraction(0, bond_identity_text="GS 2027")])
        selected_match = match_result(BondMatchStatus.PRIMARY_ISIN_MATCH)
        with (
            patch.object(
                app.pipeline,
                "validate_extraction",
                side_effect=lambda candidate, **kwargs: dict(candidate),
            ),
            patch.object(app, "get_bond_reference_index", return_value=None),
            patch.object(
                app,
                "get_government_securities_reference_index",
                return_value=None,
            ),
            patch.object(
                app.pipeline,
                "identify_extracted_bond",
                return_value=selected_match,
            ) as identify,
        ):
            response = self.client.patch(
                "/deals/review-upload/0",
                json={"isin_text": "US0378331005"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["isin_text"], "US0378331005")
        self.assertEqual(
            response.json()["user_edited_fields"],
            ["isin_text"],
        )
        self.assertEqual(
            response.json()["identification"]["status"],
            "primary_isin_match",
        )
        identify.assert_called_once()
        self.assertEqual(
            identify.call_args.args[0]["isin_text"],
            "US0378331005",
        )
        self.assertIn(
            "isin_text",
            identify.call_args.args[0]["user_edited_fields"],
        )

    def test_missing_snippet_or_message_map_returns_conflict(self):
        deal = extraction(0)
        deal.pop("snippet_text")
        self.store_session([deal])
        response = self.client.patch(
            "/deals/review-upload/0",
            json={"owner_side": "BUY"},
        )
        self.assertEqual(response.status_code, 409)
        self.assertIn("snippet", response.json()["detail"])

    def test_quantity_edit_keeps_exact_user_value(self):
        deal = extraction(0, quantity_text="3Cr")
        self.store_session([deal])
        with patch.object(
            app.pipeline,
            "validate_extraction",
            side_effect=lambda candidate, **kwargs: dict(candidate),
        ):
            response = self.client.patch(
                "/deals/review-upload/0",
                json={"quantity_text": "2.5 lakh"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["quantity_text"], "2.5 lakh")

    def test_review_endpoint_tracks_reviewed_rejected_and_default_states(self):
        self.store_session([extraction(0), extraction(1)])
        session = app.UPLOAD_SESSIONS["review-upload"]

        reviewed = self.client.post(
            "/deals/review-upload/0/review",
            json={"state": "reviewed"},
        )
        rejected = self.client.post(
            "/deals/review-upload/1/review",
            json={"state": "rejected"},
        )
        reset = self.client.post(
            "/deals/review-upload/0/review",
            json={"state": "not_reviewed"},
        )

        self.assertEqual(reviewed.status_code, 200)
        self.assertEqual(rejected.status_code, 200)
        self.assertEqual(reset.status_code, 200)
        self.assertNotIn(0, session["review_state"])
        self.assertEqual(session["review_state"][1], "rejected")

    def test_store_rejects_missing_empty_unreviewed_failed_and_invalid_indices(self):
        self.store_session(
            [extraction(0), extraction(1, extraction_failed=True)],
        )
        with patch.object(app.storage, "persist_upload") as persist:
            missing = self.client.post("/store/review-upload")
            empty = self.client.post(
                "/store/review-upload",
                json={"verified_indices": []},
            )
            unreviewed = self.client.post(
                "/store/review-upload",
                json={"verified_indices": [0]},
            )
            failed = self.client.post(
                "/store/review-upload",
                json={"verified_indices": [1]},
            )
            out_of_range = self.client.post(
                "/store/review-upload",
                json={"verified_indices": [2]},
            )
            duplicate = self.client.post(
                "/store/review-upload",
                json={"verified_indices": [0, 0]},
            )
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(empty.status_code, 400)
        self.assertEqual(unreviewed.status_code, 200)
        self.assertEqual(unreviewed.json()["deals_skipped"], 2)
        self.assertEqual(failed.status_code, 409)
        self.assertEqual(out_of_range.status_code, 422)
        self.assertEqual(duplicate.status_code, 422)
        persist.assert_not_called()

    def test_store_persists_only_reviewed_deals_and_matching_results(self):
        deals = [extraction(1), extraction(0), extraction(2)]
        results = [match_result() for _ in deals]
        self.store_session(deals, {1: "reviewed"})
        session = app.UPLOAD_SESSIONS["review-upload"]
        session["identification_results"] = results

        with patch.object(
            app.storage,
            "persist_upload",
            return_value={
                "messages_inserted": 0,
                "messages_already_present": 0,
                "transactions_inserted": 1,
                "transactions_updated": 0,
                "transactions_skipped": 0,
                "messages_stored": 0,
                "bonds_stored": 0,
                "transactions_stored": 1,
            },
        ) as persist:
            response = self.client.post(
                "/store/review-upload",
                json={"verified_indices": [1]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            persist.call_args.kwargs["validated_deals"],
            [deals[0]],
        )
        self.assertEqual(
            persist.call_args.kwargs["identification_results"],
            [results[0]],
        )

    def test_expired_upload_session_has_clear_store_error(self):
        response = self.client.post(
            "/store/expired-upload",
            json={"verified_indices": [0]},
        )
        self.assertEqual(response.status_code, 404)
        self.assertIn("expired", response.json()["detail"].lower())
        self.assertIn("upload the file again", response.json()["detail"].lower())

    def test_store_writes_only_reviewed_deal_and_its_referenced_message(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "review-store.sqlite"
            database_url = "sqlite:///" + database_path.as_posix()
            messages = [
                {
                    "message_id": "reviewed-message",
                    "sender": "Synthetic Trader",
                    "message_text": "Reviewed source",
                    "timestamp": "2026-10-26T10:00:00",
                    "is_own": False,
                    "is_media": False,
                },
                {
                    "message_id": "unreviewed-message",
                    "sender": "Synthetic Trader",
                    "message_text": "Unreviewed source",
                    "timestamp": "2026-10-26T10:01:00",
                    "is_own": False,
                    "is_media": False,
                },
            ]
            deals = [
                extraction(
                    0,
                    context_id="reviewed-context",
                    chat_key="CHAT:review",
                    message_ids=["reviewed-message"],
                    evidence_message_ids=["reviewed-message"],
                    message_number_map={"#1": "reviewed-message"},
                    evidence={"status": ["#1"]},
                    issuer_text="Reviewed issuer",
                    buyer_text="Reviewed buyer",
                ),
                extraction(
                    1,
                    context_id="unreviewed-context",
                    chat_key="CHAT:review",
                    message_ids=["unreviewed-message"],
                    evidence_message_ids=["unreviewed-message"],
                    message_number_map={"#1": "unreviewed-message"},
                    evidence={"status": ["#1"]},
                    issuer_text="Unreviewed issuer",
                    buyer_text="Unreviewed buyer",
                ),
            ]
            app._store_upload_session("review-upload", {
                "upload_id": "review-upload",
                "source_hash": "review-store-source",
                "parsed_messages": messages,
                "extractions": deals,
                "identification_results": [match_result(), match_result()],
                "review_state": {0: "reviewed"},
                "context_message_maps": {
                    "reviewed-context": {"#1": "reviewed-message"},
                    "unreviewed-context": {"#1": "unreviewed-message"},
                },
            })
            with patch.object(app.config, "DATABASE_URL", database_url):
                app.storage.init_db()
                response = self.client.post(
                    "/store/review-upload",
                    json={"verified_indices": [0, 1]},
                )
                data_response = self.client.get("/data")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["deals_stored"], 1)
            self.assertEqual(response.json()["deals_skipped"], 1)
            self.assertEqual(data_response.status_code, 200)
            data = data_response.json()
            self.assertEqual(data["counts"]["transactions"], 1)
            self.assertEqual(data["counts"]["messages"], 1)
            self.assertEqual(
                data["transactions"][0]["buyer_text"],
                "Reviewed buyer",
            )
            self.assertEqual(
                [message["message_id"] for message in data["messages"]],
                ["reviewed-message"],
            )
            self.assertNotIn(
                "Unreviewed buyer",
                str(data["transactions"]),
            )

    def test_database_health_reports_backend_without_connection_details(self):
        response = self.client.get("/health/db")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"backend": "sqlite", "ok": True, "schema_version": 6},
        )
        self.assertNotIn("DATABASE_URL", response.text)

    def test_upload_and_extract_leave_database_data_tables_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "empty-until-store.sqlite"
            database_url = "sqlite:///" + database_path.as_posix()
            message = {
                "message_id": "memory-only-message",
                "sender": "Synthetic Trader",
                "message_text": "Synthetic trade message",
                "timestamp": "2026-10-26T10:00:00",
                "group_name": "Synthetic Chat",
                "is_system": False,
                "dt": datetime(2026, 10, 26, 10, 0),
            }
            with (
                patch.object(app.config, "DATABASE_URL", database_url),
                patch.object(
                    app.pipeline,
                    "parse_raw_chat_content",
                    return_value=([message], {"media": 0, "skipped": 0}),
                ),
                patch.object(
                    app,
                    "build_contexts_from_stacks",
                    return_value=([], []),
                ),
                patch.object(app.config, "USE_DEAL_STACKS", True),
                patch.object(app.pipeline, "get_model_context_length", return_value=100),
            ):
                app.storage.init_db()
                upload = self.client.post(
                    "/upload",
                    files={"file": ("synthetic.txt", b"synthetic chat", "text/plain")},
                )
                self.assertEqual(upload.status_code, 200)
                upload_id = upload.json()["upload_id"]
                extract = self.client.post(f"/extract/{upload_id}")
                self.assertEqual(extract.status_code, 200)
                progress = None
                for _ in range(20):
                    progress_response = self.client.get(
                        f"/extract/{upload_id}/progress"
                    )
                    self.assertEqual(progress_response.status_code, 200)
                    progress = progress_response.json()
                    if progress["state"] in {"done", "failed", "cancelled"}:
                        break
                self.assertEqual(progress["state"], "done")

                connection = sqlite3.connect(database_path)
                try:
                    table_names = {
                        row[0]
                        for row in connection.execute(
                            "SELECT name FROM sqlite_master WHERE type = 'table'"
                        )
                    }
                    data_tables = table_names - {"schema_version"}
                    row_counts = {
                        table: connection.execute(
                            f'SELECT COUNT(*) FROM "{table}"'
                        ).fetchone()[0]
                        for table in data_tables
                    }
                finally:
                    connection.close()

            self.assertEqual(set(row_counts.values()), {0})
            self.assertFalse(any(name.startswith("pipeline_") for name in table_names))


if __name__ == "__main__":
    unittest.main()
