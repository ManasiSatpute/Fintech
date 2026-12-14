import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from bond_trade_extractor import app


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _mock_extraction(snippet, context_id=None):
    if "Maharashtra" in snippet:
        deal = {
            "bond_identity_text": "Maharashtra SDL 2028",
            "issuer_text": "Maharashtra",
            "maturity_text": "2028",
            "coupon_rate": 8.25,
            "quantity_text": "5Cr",
            "status": "CONCLUDED",
            "evidence": {
                "bond_identity_text": ["#1"],
                "issuer_text": ["#1"],
                "maturity_text": ["#1"],
                "coupon_rate": ["#1"],
                "quantity_text": ["#1"],
                "status": ["#5"],
            },
        }
    else:
        deal = {
            "bond_identity_text": "GS 2027",
            "maturity_text": "2027",
            "coupon_rate": 6.65,
            "quantity_text": "2Cr",
            "price": 99.10,
            "status": "CONCLUDED",
            "evidence": {
                "bond_identity_text": ["#1"],
                "maturity_text": ["#1"],
                "coupon_rate": ["#1"],
                "quantity_text": ["#1"],
                "price": ["#2"],
                "status": ["#4"],
            },
        }
    return (
        {"deals": [deal], "prompt_version": "acceptance-test"},
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )


def _wait_for_extraction(client, upload_id):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/extract/{upload_id}/progress")
        assert response.status_code == 200
        progress = response.json()
        if progress["state"] in {"done", "failed", "cancelled"}:
            return progress
        time.sleep(0.01)
    raise AssertionError("extraction job did not finish")


def test_extraction_progress_warning_has_a_dom_element():
    page = (
        PROJECT_ROOT
        / "src"
        / "bond_trade_extractor"
        / "static"
        / "index.html"
    ).read_text(encoding="utf-8")
    assert 'id="extractNoProgressWarning"' in page


def test_review_and_store_acceptance_flow(tmp_path):
    fixture = PROJECT_ROOT / "testFiles" / "chat_interleaved.txt"
    database_path = tmp_path / "acceptance.sqlite"
    database_url = "sqlite:///" + database_path.as_posix()
    app.UPLOAD_SESSIONS.clear()
    try:
        with (
            patch.object(app.config, "DATABASE_URL", database_url),
            patch.object(app.config, "USE_DEAL_STACKS", True),
            patch.object(
                app.pipeline,
                "call_llm_extraction",
                side_effect=_mock_extraction,
            ),
            patch.object(app, "get_bond_reference_index", return_value=None),
            patch.object(app.pipeline, "get_model_context_length", return_value=100),
            TestClient(app.app) as client,
        ):
            app.storage.init_db()
            upload_response = client.post(
                "/upload",
                files={
                    "file": (
                        fixture.name,
                        fixture.read_bytes(),
                        "text/plain",
                    )
                },
            )
            assert upload_response.status_code == 200
            upload_id = upload_response.json()["upload_id"]

            start_response = client.post(f"/extract/{upload_id}")
            assert start_response.status_code == 200
            progress = _wait_for_extraction(client, upload_id)
            assert progress["state"] == "done"
            assert progress["result"]["failed"] == 0

            deals = progress["result"]["extractions"]
            assert len(deals) == 2
            assert {deal["maturity_text"] for deal in deals} == {"2028", "2027"}
            assert all(deal["status"] == "CONCLUDED" for deal in deals)
            assert all(deal["status_evidence"] for deal in deals)
            assert all(deal["message_ids"] for deal in deals)
            assert set(deals[0]["message_ids"]).isdisjoint(deals[1]["message_ids"])

            reviewed_deal = next(deal for deal in deals if deal["maturity_text"] == "2028")
            other_deal = next(deal for deal in deals if deal["maturity_text"] == "2027")
            original = dict(reviewed_deal)
            edit_response = client.patch(
                f"/deals/{upload_id}/{reviewed_deal['deal_index']}",
                json={"price": 98.75},
            )
            assert edit_response.status_code == 200
            edited = edit_response.json()
            assert edited["price"] == 98.75
            for key, value in original.items():
                if key != "price":
                    assert edited[key] == value

            review_response = client.post(
                f"/deals/{upload_id}/{reviewed_deal['deal_index']}/review",
                json={"state": "reviewed"},
            )
            assert review_response.status_code == 200
            store_response = client.post(
                f"/store/{upload_id}",
                json={"verified_indices": [reviewed_deal["deal_index"]]},
            )
            assert store_response.status_code == 200
            assert store_response.json()["deals_stored"] == 1
            assert store_response.json()["deals_skipped"] == 1

            data_response = client.get("/data")
            assert data_response.status_code == 200
            data = data_response.json()
            assert data["counts"]["transactions"] == 1
            assert data["counts"]["messages"] == len(reviewed_deal["message_ids"])
            assert len(data["transactions"]) == 1
            assert data["transactions"][0]["maturity_text"] == "2028"
            stored_message_ids = {
                message["message_id"] for message in data["messages"]
            }
            assert stored_message_ids == set(reviewed_deal["message_ids"])
            assert other_deal["maturity_text"] not in str(data["transactions"])
    finally:
        app.UPLOAD_SESSIONS.clear()
