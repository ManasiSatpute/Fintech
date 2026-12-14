import copy
import hashlib
import json
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from bond_trade_extractor import pipeline


def _assert_kept_values(test_case, original, compact):
    if isinstance(original, dict):
        for key, value in original.items():
            if value is None or value in ([], {}, ""):
                test_case.assertNotIn(key, compact)
            else:
                test_case.assertIn(key, compact)
                _assert_kept_values(test_case, value, compact[key])
    elif isinstance(original, list):
        test_case.assertEqual(len(compact), len(original))
        for original_item, compact_item in zip(original, compact):
            _assert_kept_values(test_case, original_item, compact_item)
    else:
        test_case.assertEqual(compact, original)


class LeanPromptTests(unittest.TestCase):
    def test_stripped_examples_validate_and_preserve_every_nonempty_value(self):
        original_examples = copy.deepcopy(pipeline.EXTRACTION_EXAMPLES)
        with patch.object(pipeline.config, "PROMPT_EXAMPLES_LEAN", True):
            formatted = json.loads(pipeline.format_examples_for_prompt())

        self.assertEqual(len(formatted), 10)
        self.assertEqual(pipeline.EXTRACTION_EXAMPLES, original_examples)
        for original, compact in zip(original_examples, formatted):
            pipeline.ExtractionResult.model_validate(compact["expected"])
            _assert_kept_values(
                self,
                original["expected"],
                compact["expected"],
            )
            self.assertEqual(compact["conversation"], original["conversation"])

    def test_system_prompt_and_glossary_match_the_prechange_text(self):
        self.assertEqual(
            hashlib.sha256(
                pipeline.EXTRACTION_SYSTEM_PROMPT.encode("utf-8")
            ).hexdigest(),
            "b5709e14a9b7fd21d4d6a7a4071bb0b3b137fcca4e3ed42d251c5cc4136ecbbc",
        )
        self.assertEqual(
            hashlib.sha256(
                pipeline.format_lexicon_glossary().encode("utf-8")
            ).hexdigest(),
            "1d78ed398c7f2161d9baaa28e2b61e7a8fdceff0f10bd2840fecad05621cf594",
        )

    def test_lean_false_reproduces_the_previous_prompt(self):
        snippet = "synthetic conversation"
        previous_prompt = (
            f"{pipeline.EXTRACTION_SYSTEM_PROMPT}\n\n"
            "Compact conversation glossary (intent hints only, not decisions):\n"
            f"{pipeline.format_lexicon_glossary()}\n\n"
            "Synthetic examples (illustrative only):\n"
            f"{json.dumps(pipeline.EXTRACTION_EXAMPLES, ensure_ascii=False, indent=2)}"
        )
        for provider in ("ollama", "groq"):
            with self.subTest(provider=provider):
                previous_error = (
                    "synthetic validation failure"
                    if provider == "groq"
                    else None
                )
                with patch.object(pipeline.config, "PROMPT_EXAMPLES_LEAN", False):
                    prompt = pipeline._extraction_prompt(
                        snippet,
                        previous_error=previous_error,
                        provider=provider,
                    )

                expected_prompt = (
                    f"{previous_prompt}\n\nConversation Window:\n{snippet}"
                )
                if provider == "groq":
                    expected_prompt += (
                        "\n\nYour previous response failed schema/JSON validation. "
                        "Correct the response using this error; do not repeat the failure:\n"
                        "synthetic validation failure"
                    )
                    schema = json.dumps(
                        pipeline.ExtractionResult.model_json_schema(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    expected_prompt += (
                        "\n\nReturn exactly one JSON object and no other text. "
                        "The JSON object must match this schema:\n"
                        f"{schema}"
                    )
                self.assertEqual(prompt, expected_prompt)

        with patch.object(pipeline.config, "PROMPT_EXAMPLES_LEAN", False):
            ollama_prompt_with_error = pipeline._extraction_prompt(
                snippet,
                previous_error="synthetic validation failure",
                provider="ollama",
            )
        self.assertEqual(
            ollama_prompt_with_error,
            previous_prompt
            + "\n\nConversation Window:\n"
            + snippet
            + "\n\nYour previous response failed schema/JSON validation. "
            "Correct the response using this error; do not repeat the failure:\n"
            "synthetic validation failure",
        )

    def test_lean_prompt_is_compact_and_has_a_stable_static_prefix(self):
        with patch.object(pipeline.config, "PROMPT_EXAMPLES_LEAN", True):
            first = pipeline._extraction_prompt("first conversation", provider="ollama")
            second = pipeline._extraction_prompt("different conversation", provider="ollama")
            tiny = pipeline._extraction_prompt("", provider="ollama")

        marker = "Conversation Window:\n"
        first_prefix, _, first_context = first.partition(marker)
        second_prefix, _, second_context = second.partition(marker)
        self.assertEqual(first_prefix, second_prefix)
        self.assertEqual(first_context, "first conversation")
        self.assertEqual(second_context, "different conversation")
        fixed_chars = len(tiny) - len(marker)
        self.assertLess(fixed_chars, 11000)

    def test_result_records_prompt_version_and_lean_setting(self):
        fake_client = SimpleNamespace(
            invoke=lambda _prompt: (
                '{"deals":[]}',
                {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )
        )
        with (
            patch.object(pipeline.config, "PROMPT_EXAMPLES_LEAN", True),
            patch.object(pipeline.config, "LLM_PROVIDER", "ollama"),
            patch.object(
                pipeline.llm_client,
                "get_llm_client",
                return_value=fake_client,
            ),
        ):
            result, _ = pipeline.call_llm_extraction("tiny conversation")

        self.assertEqual(result["prompt_version"], pipeline.PROMPT_VERSION)
        self.assertTrue(result["prompt_examples_lean"])

    def test_contexts_with_any_required_signal_are_never_skipped(self):
        signal_texts = (
            "US0378331005",
            "yield 8.10",
            "price 99.25",
            "5 cr",
            "5 lakh",
            "confirmed",
            "pass",
        )
        for index, text in enumerate(signal_texts):
            with self.subTest(text=text):
                message = {
                    "sender": "Trader",
                    "message_text": text,
                    "dt": datetime(2026, 10, 1, 10, index),
                    "group_name": "Desk",
                    "chat_key": f"CHAT:{index}",
                    "chat_name": "Desk",
                    "chat_type": "PRIVATE",
                    "message_id": f"message-{index}",
                    "is_media": False,
                    "is_system": False,
                    "noise_label": "none",
                }
                with patch.object(pipeline.config, "RELEVANCE_THRESHOLD", 99):
                    contexts, skipped = pipeline.group_into_trade_contexts(
                        [message],
                        return_skipped=True,
                    )

                self.assertEqual(len(contexts), 1)
                self.assertEqual(skipped, [])

    def test_context_without_trade_signal_is_skipped_with_reason(self):
        for index, text in enumerate(("hello there", "Samman NCD")):
            with self.subTest(text=text):
                message = {
                    "sender": "Trader",
                    "message_text": text,
                    "dt": datetime(2026, 10, 1, 10, index),
                    "group_name": "Desk",
                    "chat_key": f"CHAT:no-signal-{index}",
                    "chat_name": "Desk",
                    "chat_type": "PRIVATE",
                    "message_id": f"message-no-signal-{index}",
                    "is_media": False,
                    "is_system": False,
                    "noise_label": "none",
                }
                with patch.object(pipeline.config, "RELEVANCE_THRESHOLD", 1):
                    contexts, skipped = pipeline.group_into_trade_contexts(
                        [message],
                        return_skipped=True,
                    )

                self.assertEqual(contexts, [])
                self.assertEqual(skipped[0]["skip_reason"], "no_trade_signal")
                if text == "Samman NCD":
                    self.assertGreaterEqual(
                        skipped[0]["relevance_score"],
                        pipeline.config.RELEVANCE_THRESHOLD,
                    )


if __name__ == "__main__":
    unittest.main()
