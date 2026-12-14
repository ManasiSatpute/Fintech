import json
import logging
import os
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from bond_trade_extractor import app
from bond_trade_extractor import config
from bond_trade_extractor import llm_client
from bond_trade_extractor import pipeline
from scripts.audit_redaction import audit_snippet


ROOT = Path(__file__).resolve().parents[1]


class HostedSafeguardTests(unittest.TestCase):
    def tearDown(self):
        app.UPLOAD_SESSIONS.clear()

    def test_notice_endpoint_reports_host_and_policy_without_a_model_call(self):
        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(config, "LLM_API_KEY", "synthetic-key"),
            patch.object(
                config,
                "LLM_BASE_URL",
                "https://api.groq.com/openai/v1",
            ),
            patch.object(config, "HOSTED_LLM_REQUIRE_CONFIRM", True),
            patch.object(config, "ALLOW_HOSTED_LLM", True),
            patch.object(llm_client, "get_llm_client") as get_client,
            TestClient(app.app) as client,
        ):
            response = client.get("/llm/notice")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "provider": "groq",
                "provider_host": "api.groq.com",
                "remote": True,
                "require_confirmation": True,
                "allowed": True,
            },
        )
        get_client.assert_not_called()

    def test_remote_ollama_is_reported_as_remote(self):
        with (
            patch.object(config, "LLM_PROVIDER", "ollama"),
            patch.dict(os.environ, {"OLLAMA_HOST": "http://192.0.2.10:11434"}),
        ):
            self.assertTrue(llm_client.is_remote_provider())
            self.assertEqual(llm_client.base_url_host(), "192.0.2.10")

    def test_local_ollama_is_not_reported_as_remote(self):
        with (
            patch.object(config, "LLM_PROVIDER", "ollama"),
            patch.dict(os.environ, {"OLLAMA_HOST": "http://localhost:11434"}),
        ):
            self.assertFalse(llm_client.is_remote_provider())

    def test_remote_extraction_is_blocked_before_any_provider_call(self):
        app._store_upload_session("blocked-upload", {
            "upload_id": "blocked-upload",
            "parsed_messages": [],
            "parse_report": {},
        })
        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(config, "LLM_API_KEY", None),
            patch.object(
                config,
                "LLM_BASE_URL",
                "https://api.groq.com/openai/v1",
            ),
            patch.object(config, "ALLOW_HOSTED_LLM", False),
            patch.object(app.pipeline, "call_llm_extraction") as extract,
            TestClient(app.app) as client,
        ):
            response = client.post("/extract/blocked-upload")

        self.assertEqual(response.status_code, 403)
        self.assertIn("ALLOW_HOSTED_LLM=false", response.json()["detail"])
        extract.assert_not_called()

    def test_remote_health_check_does_not_call_provider_when_disabled(self):
        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(config, "LLM_API_KEY", "synthetic-key"),
            patch.object(
                config,
                "LLM_BASE_URL",
                "https://api.groq.com/openai/v1",
            ),
            patch.object(config, "ALLOW_HOSTED_LLM", False),
            patch.object(llm_client, "get_llm_client") as get_client,
            TestClient(app.app) as client,
        ):
            response = client.get("/llm/health")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ok"])
        self.assertEqual(
            response.json()["error_category"],
            "hosted_llm_disabled",
        )
        get_client.assert_not_called()

    def test_audit_reports_only_counts_and_message_numbers(self):
        message = {
            "message_id": "synthetic-message",
            "chat_name": "Desk",
            "chat_type": "PRIVATE",
            "sender": "Alice",
            "sender_number": "",
            "receiver_number": "",
            "is_own": False,
            "is_media": False,
            "message_text": (
                "Call +1 415 555 2671, email desk@example.test, "
                "visit https://example.test/trade and mention @BrokerDesk."
            ),
            "replying_to": "",
            "dt": datetime(2026, 10, 1, 10, 0),
        }
        with (
            patch.object(config, "PII_MASKING_ENABLED", True),
            patch.object(config, "MASK_PERSON_NAMES", False),
        ):
            snippet, _ = pipeline.format_context_snippet([message], "Desk")
            report = audit_snippet(
                snippet,
                sender_names=["Alice"],
                include_sender_names=True,
            )

        self.assertEqual(report["phone_numbers"], {
            "count": 0,
            "message_numbers": [],
        })
        self.assertEqual(report["emails"], {"count": 0, "message_numbers": []})
        self.assertEqual(report["urls"], {"count": 0, "message_numbers": []})
        self.assertEqual(report["mentions"], {
            "count": 1,
            "message_numbers": [1],
        })
        self.assertEqual(report["sender_names"], {
            "count": 1,
            "message_numbers": [1],
        })
        serialized = json.dumps(report)
        for sensitive_value in (
            "+1 415 555 2671",
            "desk@example.test",
            "https://example.test/trade",
            "Alice",
            "@BrokerDesk",
        ):
            self.assertNotIn(sensitive_value, serialized)

    def test_audit_counts_remaining_sensitive_patterns_without_echoing_them(self):
        snippet = (
            "Chat: Desk\nType: PRIVATE\nDate: 2026-10-01\n"
            "#1 [10:00:00] Alice: Call +1 415 555 2671, "
            "email desk@example.test, visit https://example.test/t "
            "or message @BrokerDesk."
        )
        report = audit_snippet(
            snippet,
            sender_names=["Alice"],
            include_sender_names=True,
        )

        for category in (
            "phone_numbers",
            "emails",
            "urls",
            "mentions",
            "sender_names",
        ):
            self.assertEqual(report[category]["count"], 1)
            self.assertEqual(report[category]["message_numbers"], [1])
        serialized = json.dumps(report)
        for sensitive_value in (
            "+1 415 555 2671",
            "desk@example.test",
            "https://example.test/t",
            "Alice",
            "@BrokerDesk",
        ):
            self.assertNotIn(sensitive_value, serialized)

    def test_extraction_logs_never_include_fixture_message_text(self):
        chat_file = ROOT / "testFiles" / "chat_multiple_deals.txt"
        raw_text = chat_file.read_text(encoding="utf-8-sig")
        messages = pipeline.parse_raw_chat_content(raw_text, chat_file.stem)
        app._store_upload_session("log-audit-upload", {
            "upload_id": "log-audit-upload",
            "parsed_messages": messages,
            "parse_report": {},
        })
        fake_client = SimpleNamespace(
            invoke=Mock(return_value=(
                '{"deals":[]}',
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                    "reasoning_tokens": 0,
                },
            ))
        )

        with (
            patch.object(config, "LLM_PROVIDER", "ollama"),
            patch.object(config, "ALLOW_HOSTED_LLM", True),
            patch.dict(os.environ, {"OLLAMA_HOST": "http://localhost:11434"}),
            patch.object(
                pipeline.llm_client,
                "get_llm_client",
                return_value=fake_client,
            ),
            patch.object(pipeline, "get_model_context_length", return_value=100),
            self.assertLogs(level=logging.INFO) as captured,
            TestClient(app.app) as client,
        ):
            response = client.post("/extract/log-audit-upload")
            self.assertEqual(response.status_code, 200)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                progress = client.get(
                    "/extract/log-audit-upload/progress"
                ).json()
                if progress["state"] == "done":
                    break
                if progress["state"] in {"failed", "cancelled"}:
                    self.fail(f"Extraction job ended as {progress['state']}")
                time.sleep(0.01)
            else:
                self.fail("Extraction job did not finish in time")

        self.assertEqual(response.status_code, 200)
        self.assertGreater(fake_client.invoke.call_count, 0)
        log_output = "\n".join(captured.output)
        for message in messages:
            text = message.get("message_text", "").strip()
            if len(text) >= 12:
                self.assertNotIn(text, log_output)

    def test_page_contains_provider_banner_and_session_confirmation(self):
        page = (ROOT / "src" / "bond_trade_extractor" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="providerNotice"', page)
        self.assertIn("Chat text is sent to ${policy.provider_host}.", page)
        self.assertIn("window.confirm(", page)
        self.assertIn("sessionStorage.getItem(confirmationKey)", page)
        self.assertIn("sessionStorage.setItem(confirmationKey, 'confirmed')", page)


if __name__ == "__main__":
    unittest.main()
