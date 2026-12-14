import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from bond_trade_extractor import app


def context(context_id, start):
    return {
        "context_id": context_id,
        "chat_key": "CHAT:synthetic",
        "chat_name": "Synthetic",
        "chat_type": "GROUP",
        "message_ids": [f"message-{context_id}"],
        "start": start,
        "group_name": "Synthetic",
        "messages": [],
        "message_indices": [],
        "snippet_text": context_id,
        "message_number_map": {"#1": f"message-{context_id}"},
    }


def wait_for_progress(client, upload_id, terminal_states=("done",)):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/extract/{upload_id}/progress")
        if response.status_code != 200:
            raise AssertionError(response.text)
        progress = response.json()
        if progress["state"] in terminal_states:
            return progress
        time.sleep(0.01)
    raise AssertionError("Extraction job did not finish in time")


class ExtractionJobTests(unittest.TestCase):
    def setUp(self):
        app.UPLOAD_SESSIONS.clear()

    def tearDown(self):
        app.UPLOAD_SESSIONS.clear()

    def add_session(self, upload_id, contexts, skipped=None):
        app._store_upload_session(upload_id, {
            "upload_id": upload_id,
            "parsed_messages": [],
            "parse_report": {},
        })
        return patch.object(
            app.pipeline,
            "group_into_trade_contexts",
            return_value=(contexts, skipped or []),
        )

    def test_concurrency_order_failure_progress_and_legacy_result_shape(self):
        upload_id = "ordered-job"
        contexts = [
            context("late", "2026-01-03"),
            context("failed", "2026-01-02"),
            context("early", "2026-01-01"),
        ]
        active = 0
        max_active = 0
        active_lock = threading.Lock()

        def fake_extract(snippet, context_id=None):
            nonlocal active, max_active
            with active_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.05)
                if snippet == "failed":
                    raise RuntimeError("synthetic context failure")
                return (
                    {
                        "deals": [{"status": "PENDING"}],
                        "prompt_version": "synthetic",
                    },
                    {
                        "prompt_tokens": 2,
                        "completion_tokens": 3,
                        "total_tokens": 5,
                        "reasoning_tokens": 1,
                    },
                )
            finally:
                with active_lock:
                    active -= 1

        with (
            self.add_session(
                upload_id,
                contexts,
                [context("skipped", "2026-01-04")],
            ),
            patch.object(app.config, "MAX_CONTEXTS", None),
            patch.object(app.config, "USE_DEAL_STACKS", False),
            patch.object(app.config, "LLM_CONCURRENCY", 3),
            patch.object(
                app.pipeline,
                "call_llm_extraction",
                side_effect=fake_extract,
            ),
            patch.object(
                app.pipeline,
                "validate_extraction",
                side_effect=lambda deal, **_kwargs: dict(deal),
            ),
            patch.object(
                app.pipeline,
                "identify_extracted_bond",
                side_effect=lambda deal, *_args: deal["context_id"],
            ),
            patch.object(
                app,
                "identification_summary",
                side_effect=lambda value: {"status": value},
            ),
            patch.object(app, "get_bond_reference_index", return_value=None),
            patch.object(app.pipeline, "get_model_context_length", return_value=100),
            TestClient(app.app) as client,
        ):
            start = client.post(f"/extract/{upload_id}")
            self.assertEqual(start.status_code, 200)
            self.assertEqual(
                set(start.json()),
                {"job_id", "contexts_total"},
            )
            self.assertEqual(start.json()["contexts_total"], 3)
            progress = wait_for_progress(client, upload_id)

        self.assertEqual(progress["state"], "done")
        self.assertEqual(progress["contexts_total"], 3)
        self.assertEqual(progress["contexts_done"], 3)
        self.assertEqual(progress["contexts_failed"], 1)
        self.assertEqual(progress["skipped"], 1)
        self.assertEqual(len(progress["context_errors"]), 1)
        self.assertEqual(max_active, 3)
        result = progress["result"]
        self.assertEqual(
            set(result),
            {
                "upload_id",
                "trade_contexts_count",
                "contexts_detected",
                "total_contexts_detected",
                "skipped_low_relevance",
                "skipped_context_limit",
                "messages_parsed",
                "media",
                "system",
                "skipped_on_parse",
                "processed",
                "failed",
                "context_errors",
                "deals_by_status",
                "identification_by_status",
                "bond_reference_error",
                "needs_review_count",
                "extractions",
                "prompt_version",
                "prompt_examples_lean",
                "token_usage",
                "llm_usage",
                "context_window",
                "unassigned_messages",
            },
        )
        self.assertEqual(
            [deal["context_id"] for deal in result["extractions"]],
            ["early", "failed", "late"],
        )
        self.assertEqual(
            [
                match if match is None else match
                for match in app.UPLOAD_SESSIONS[upload_id][
                    "identification_results"
                ]
            ],
            ["early", None, "late"],
        )

    def test_cancel_stops_scheduling_and_keeps_finished_results(self):
        upload_id = "cancel-job"
        contexts = [
            context("first", "2026-01-01"),
            context("second", "2026-01-02"),
            context("third", "2026-01-03"),
        ]
        call_started = threading.Event()
        release_call = threading.Event()
        calls = []

        def blocked_extract(snippet, context_id=None):
            calls.append(snippet)
            call_started.set()
            release_call.wait(timeout=5)
            return (
                {
                    "deals": [{"status": "PENDING"}],
                    "prompt_version": "synthetic",
                },
                {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            )

        with (
            self.add_session(upload_id, contexts),
            patch.object(app.config, "MAX_CONTEXTS", None),
            patch.object(app.config, "USE_DEAL_STACKS", False),
            patch.object(app.config, "LLM_CONCURRENCY", 1),
            patch.object(
                app.pipeline,
                "call_llm_extraction",
                side_effect=blocked_extract,
            ),
            patch.object(
                app.pipeline,
                "validate_extraction",
                side_effect=lambda deal, **_kwargs: dict(deal),
            ),
            patch.object(app, "get_bond_reference_index", return_value=None),
            patch.object(app.pipeline, "get_model_context_length", return_value=100),
            TestClient(app.app) as client,
        ):
            start = client.post(f"/extract/{upload_id}")
            self.assertEqual(start.status_code, 200)
            self.assertTrue(call_started.wait(timeout=2))
            before_cancel = client.get(
                f"/extract/{upload_id}/progress"
            ).json()
            self.assertEqual(before_cancel["state"], "running")
            self.assertEqual(before_cancel["contexts_done"], 0)
            self.assertEqual(before_cancel["contexts_total"], 3)
            cancel_response = client.post(f"/extract/{upload_id}/cancel")
            self.assertEqual(cancel_response.status_code, 200)
            release_call.set()
            progress = wait_for_progress(
                client,
                upload_id,
                terminal_states=("cancelled",),
            )

        self.assertEqual(progress["state"], "cancelled")
        self.assertEqual(progress["contexts_done"], 1)
        self.assertEqual(progress["contexts_failed"], 0)
        self.assertEqual(progress["skipped"], 2)
        self.assertEqual(calls, ["first"])
        self.assertNotIn("result", progress)
        self.assertEqual(
            [
                deal["context_id"]
                for deal in app.UPLOAD_SESSIONS[upload_id]["extractions"]
            ],
            ["first"],
        )


if __name__ == "__main__":
    unittest.main()
