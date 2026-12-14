import importlib
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from bond_trade_extractor import app
from bond_trade_extractor import config
from bond_trade_extractor import llm_client
from bond_trade_extractor import pipeline


def usage():
    return {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "reasoning_tokens": 2,
    }


def fake_completion(content='{"ok":true}'):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content)),
        ],
        usage=SimpleNamespace(
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
        ),
    )


class LLMClientTests(unittest.TestCase):
    def tearDown(self):
        llm_client._cached_client.cache_clear()

    def test_selects_configured_hosted_provider_and_ollama(self):
        fake_ollama = Mock()
        with (
            patch.object(config, "LLM_PROVIDER", "ollama"),
            patch.object(config, "MODEL_NAME", "local-model"),
            patch.object(
                llm_client,
                "_ollama_timeout_kwargs",
                return_value={"client_kwargs": {"timeout": 60}},
            ),
            patch.object(llm_client, "ChatOllama", return_value=fake_ollama) as ollama,
        ):
            adapter = llm_client.get_llm_client({"type": "object"})
            self.assertEqual(adapter.provider, "ollama")
            self.assertEqual(ollama.call_args.kwargs["model"], "local-model")
            self.assertEqual(ollama.call_args.kwargs["format"], {"type": "object"})
            self.assertEqual(
                ollama.call_args.kwargs["client_kwargs"],
                {"timeout": config.LLM_TIMEOUT_SECONDS},
            )

        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(config, "MODEL_NAME", "openai/gpt-oss-120b"),
            patch.object(config, "LLM_API_KEY", "synthetic-key"),
            patch.object(config, "LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            patch.object(llm_client, "OpenAI") as openai,
        ):
            openai.return_value = Mock()
            adapter = llm_client.get_llm_client()

        self.assertEqual(adapter.provider, "groq")
        self.assertEqual(
            openai.call_args.kwargs["base_url"],
            "https://api.groq.com/openai/v1",
        )

    def test_all_hosted_provider_selection_uses_expected_base_url(self):
        providers = {
            "groq": "https://api.groq.com/openai/v1",
            "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "openai_compatible": "https://example.test/v1",
        }
        for provider, base_url in providers.items():
            with self.subTest(provider=provider):
                llm_client._cached_client.cache_clear()
                with (
                    patch.object(config, "LLM_PROVIDER", provider),
                    patch.object(config, "LLM_API_KEY", "synthetic-key"),
                    patch.object(config, "LLM_BASE_URL", base_url),
                    patch.object(llm_client, "OpenAI") as openai,
                ):
                    openai.return_value = Mock()
                    adapter = llm_client.get_llm_client()
                self.assertEqual(adapter.provider, provider)
                self.assertEqual(openai.call_args.kwargs["base_url"], base_url)

    def test_hosted_provider_requires_a_key_without_echoing_it(self):
        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(config, "LLM_API_KEY", None),
        ):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                llm_client.validate_provider_config()

    def test_provider_specific_api_key_fallback(self):
        original_database_url = config.DATABASE_URL
        try:
            with patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "LLM_API_KEY": "",
                    "GEMINI_API_KEY": "synthetic-gemini-key",
                },
            ):
                importlib.reload(config)
                self.assertEqual(config.LLM_API_KEY, "synthetic-gemini-key")
        finally:
            importlib.reload(config)
            config.DATABASE_URL = original_database_url

    def test_dotenv_does_not_override_shell_environment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dotenv_path = Path(temp_dir) / ".env"
            dotenv_path.write_text(
                "LLM_TEST_ENV_SETTING=from-file\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"LLM_TEST_ENV_SETTING": "from-shell"}):
                config._load_dotenv(dotenv_path)
                self.assertEqual(
                    os.environ["LLM_TEST_ENV_SETTING"],
                    "from-shell",
                )

    def test_openai_request_options_and_reasoning_effort_are_model_specific(self):
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=Mock(return_value=fake_completion())
                )
            )
        )
        with (
            patch.object(config, "LLM_MAX_OUTPUT_TOKENS", 1234),
            patch.object(config, "LLM_REASONING_EFFORT", "medium"),
        ):
            reasoning_adapter = llm_client.LLMClientAdapter(
                fake_client,
                "groq",
                "openai/gpt-oss-120b",
            )
            text, call_usage = reasoning_adapter.invoke("small prompt")
            reasoning_arguments = fake_client.chat.completions.create.call_args.kwargs
            self.assertEqual(text, '{"ok":true}')
            self.assertEqual(call_usage["reasoning_tokens"], 2)
            self.assertEqual(
                reasoning_arguments["max_completion_tokens"],
                1234,
            )
            self.assertEqual(
                reasoning_arguments["extra_body"],
                {"reasoning_effort": "medium"},
            )

            for model in (
                "openai/gpt-oss-20b",
                "llama-3.3-70b-versatile",
                "allam-2-7b",
            ):
                fake_client.chat.completions.create.reset_mock(
                    return_value=True,
                    side_effect=True,
                )
                fake_client.chat.completions.create.return_value = fake_completion()
                adapter = llm_client.LLMClientAdapter(
                    fake_client,
                    "groq",
                    model,
                )
                adapter.invoke("small prompt")
                arguments = fake_client.chat.completions.create.call_args.kwargs
                if model == "openai/gpt-oss-20b":
                    self.assertEqual(
                        arguments["extra_body"],
                        {"reasoning_effort": "medium"},
                    )
                else:
                    self.assertNotIn("reasoning_effort", arguments)
                    self.assertNotIn("extra_body", arguments)

            fake_client.chat.completions.create.reset_mock(
                return_value=True,
                side_effect=True,
            )
            fake_client.chat.completions.create.return_value = fake_completion()
            regular_adapter = llm_client.LLMClientAdapter(
                fake_client,
                "gemini",
                "gemini-2.5-flash",
            )
            regular_adapter.invoke("small prompt")
            regular_arguments = fake_client.chat.completions.create.call_args.kwargs
            self.assertNotIn("extra_body", regular_arguments)

    def test_reasoning_effort_uses_direct_argument_when_supported(self):
        class DirectCompletions:
            def __init__(self):
                self.arguments = None

            def create(self, *, reasoning_effort=None, **kwargs):
                self.arguments = {
                    **kwargs,
                    "reasoning_effort": reasoning_effort,
                }
                return fake_completion()

        completions = DirectCompletions()
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=completions,
            )
        )
        with patch.object(config, "LLM_REASONING_EFFORT", "high"):
            adapter = llm_client.LLMClientAdapter(
                fake_client,
                "groq",
                "openai/gpt-oss-120b",
            )
            adapter.invoke("small prompt")

        self.assertEqual(
            completions.arguments["reasoning_effort"],
            "high",
        )
        self.assertNotIn("extra_body", completions.arguments)

    def test_tpm_limiter_waits_for_the_previous_window_without_real_sleep(self):
        now = [0.0]
        sleeps = []

        def fake_sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds

        limiter = llm_client._TokenRateLimiter(
            max_tpm=10,
            max_output_tokens=2,
            clock=lambda: now[0],
            sleep=fake_sleep,
        )
        prompt = "x" * 32
        limiter.acquire(prompt)
        limiter.acquire(prompt)
        self.assertEqual(sleeps, [60.0])

    def test_health_endpoint_returns_safe_provider_status(self):
        fake_client = SimpleNamespace(invoke=Mock(return_value=("{}", usage())))
        secret = "synthetic-health-api-key"
        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(config, "MODEL_NAME", "synthetic-model"),
            patch.object(config, "LLM_API_KEY", secret),
            patch.object(
                config,
                "LLM_BASE_URL",
                "https://api.groq.com/openai/v1",
            ),
            patch.object(llm_client, "get_llm_client", return_value=fake_client),
            TestClient(app.app) as client,
        ):
            response = client.get("/llm/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["provider"], "groq")
        self.assertEqual(body["model"], "synthetic-model")
        self.assertEqual(body["base_url_host"], "api.groq.com")
        self.assertTrue(body["ok"])
        self.assertIsNone(body["error_category"])
        self.assertNotIn(secret, response.text)
        fake_client.invoke.assert_called_once_with(
            'Return exactly one JSON object: {"ok":true}'
        )

    def test_startup_fails_clearly_when_hosted_key_is_missing(self):
        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(config, "LLM_API_KEY", None),
            self.assertRaisesRegex(ValueError, "LLM_API_KEY is required"),
        ):
            with TestClient(app.app):
                pass


class PipelineProviderTests(unittest.TestCase):
    def invoke_with_responses(self, responses, provider="ollama"):
        fake_client = SimpleNamespace(invoke=Mock(side_effect=responses))
        with (
            patch.object(config, "LLM_PROVIDER", provider),
            patch.object(
                pipeline.llm_client,
                "get_llm_client",
                return_value=fake_client,
            ),
        ):
            result, tokens = pipeline.call_llm_extraction(
                "synthetic context",
                context_id="synthetic-context",
            )
        return result, tokens, fake_client

    def test_removes_code_fences_and_think_blocks(self):
        result, _, fake_client = self.invoke_with_responses([
            (
                '<think>internal reasoning</think>\n```json\n{"deals":[]}\n```',
                usage(),
            )
        ])
        self.assertEqual(result["deals"], [])
        self.assertEqual(fake_client.invoke.call_count, 1)

    def test_empty_content_is_invalid_model_response(self):
        with patch.object(config, "LLM_RETRIES", 0):
            result, tokens, _ = self.invoke_with_responses([("", usage())])
        self.assertTrue(result["extraction_failed"])
        self.assertEqual(result["error_category"], "invalid_model_response")
        self.assertEqual(tokens["attempts"], 1)

    def test_rate_limit_retries_after_header_then_succeeds(self):
        rate_limited = RuntimeError("rate limited")
        rate_limited.status_code = 429
        rate_limited.response = SimpleNamespace(headers={"Retry-After": "2"})
        with (
            patch.object(config, "LLM_MAX_RATE_LIMIT_RETRIES", 3),
            patch("bond_trade_extractor.pipeline.time.sleep") as sleep,
        ):
            result, tokens, fake_client = self.invoke_with_responses([
                rate_limited,
                ('{"deals":[]}', usage()),
            ])
        self.assertEqual(result["deals"], [])
        self.assertEqual(tokens["attempts"], 2)
        sleep.assert_called_once_with(2.0)
        self.assertEqual(fake_client.invoke.call_count, 2)

    def test_http_errors_and_timeout_are_not_retried(self):
        for error, expected_category in (
            (self._http_error(413), "request_too_large"),
            (RuntimeError("request too large"), "request_too_large"),
            (self._http_error(402), "provider_auth_or_billing"),
            (TimeoutError("synthetic timeout"), "timeout"),
            (ConnectionError("synthetic connection failure"), "provider_error"),
        ):
            with self.subTest(category=expected_category):
                with patch.object(config, "LLM_RETRIES", 1):
                    result, tokens, fake_client = self.invoke_with_responses(
                        [error]
                    )
                self.assertTrue(result["extraction_failed"])
                self.assertEqual(result["error_category"], expected_category)
                self.assertEqual(tokens["attempts"], 1)
                self.assertEqual(fake_client.invoke.call_count, 1)
                if expected_category == "request_too_large":
                    self.assertIn("per-request or per-minute", result["error"])

    @staticmethod
    def _http_error(status_code):
        error = RuntimeError("synthetic provider failure")
        error.status_code = status_code
        return error

    def test_invalid_json_retries_once_with_guidance(self):
        with patch.object(config, "LLM_RETRIES", 1):
            result, tokens, fake_client = self.invoke_with_responses([
                ("not-json", usage()),
                ('{"deals":[]}', usage()),
            ])
        self.assertEqual(result["deals"], [])
        self.assertEqual(tokens["attempts"], 2)
        self.assertIn(
            "failed schema/JSON validation",
            fake_client.invoke.call_args_list[1].args[0],
        )

    def test_hosted_prompt_includes_compact_schema_but_ollama_prompt_does_not(self):
        compact_schema = json.dumps(
            pipeline.ExtractionResult.model_json_schema(),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        hosted_prompt = pipeline._extraction_prompt(
            "synthetic context",
            provider="groq",
        )
        ollama_prompt = pipeline._extraction_prompt(
            "synthetic context",
            provider="ollama",
        )
        self.assertIn(compact_schema, hosted_prompt)
        self.assertIn("exactly one JSON object", hosted_prompt)
        self.assertNotIn(compact_schema, ollama_prompt)
        self.assertEqual(
            pipeline.get_prompt_version("groq"),
            pipeline.HOSTED_PROMPT_VERSION,
        )
        self.assertEqual(
            pipeline.get_prompt_version("ollama"),
            pipeline.PROMPT_VERSION,
        )

    def test_hosted_context_length_does_not_query_ollama(self):
        with (
            patch.object(config, "LLM_PROVIDER", "groq"),
            patch.object(pipeline.ollama, "Client") as ollama_client,
        ):
            length = pipeline.get_model_context_length()
        self.assertEqual(length, config.MODEL_CONTEXT_LENGTH_FALLBACK)
        ollama_client.assert_not_called()

    def test_api_key_is_never_logged(self):
        secret = "synthetic-private-api-key"
        provider_error = self._http_error(402)
        provider_error.args = (secret,)
        with self.assertLogs(
            "bond_trade_extractor.pipeline",
            level=logging.INFO,
        ) as captured:
            result, _, _ = self.invoke_with_responses(
                [provider_error],
                provider="groq",
            )
        self.assertNotIn(secret, "\n".join(captured.output))
        self.assertNotIn(secret, str(result))


if __name__ == "__main__":
    unittest.main()
