import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app
from bond_matching import BondMatchResult, BondMatchStatus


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
        "status": "INITIATED",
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
        with patch.object(app.db, "persist_upload") as persist:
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
        self.assertEqual(unreviewed.status_code, 409)
        self.assertEqual(failed.status_code, 409)
        self.assertEqual(out_of_range.status_code, 422)
        self.assertEqual(duplicate.status_code, 422)
        persist.assert_not_called()

    def test_store_persists_only_reviewed_deals_and_matching_results(self):
        deals = [extraction(0), extraction(1), extraction(2)]
        results = [match_result() for _ in deals]
        self.store_session(deals, {1: "reviewed"})
        session = app.UPLOAD_SESSIONS["review-upload"]
        session["identification_results"] = results

        with patch.object(
            app.db,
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
            [deals[1]],
        )
        self.assertEqual(
            persist.call_args.kwargs["identification_results"],
            [results[1]],
        )


if __name__ == "__main__":
    unittest.main()
