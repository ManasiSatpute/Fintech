"""Compare extraction results using legacy and lean example prompt formats."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bond_trade_extractor import config
from bond_trade_extractor import pipeline


DISPLAY_FIELDS = (
    ("status", "status"),
    ("owner_side", "owner_side"),
    ("yield", "ytm"),
    ("quantity", "quantity_text"),
    ("bond_text", "bond_identity_text"),
)


def run_variant(
    contexts: List[Dict[str, Any]],
    lean: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    config.PROMPT_EXAMPLES_LEAN = lean
    results = []
    totals = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    for context in contexts:
        result, usage = pipeline.call_llm_extraction(
            context["snippet_text"],
            context_id=context["context_id"],
        )
        totals["calls"] += 1
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            totals[name] += usage.get(name, 0)
        results.append(result)
    return results, totals


def compare(chat_file: Path) -> None:
    messages = pipeline.parse_raw_chat_content(
        chat_file.read_text(encoding="utf-8-sig"),
        chat_file.stem,
    )
    contexts = pipeline.group_into_trade_contexts(messages)
    original_setting = config.PROMPT_EXAMPLES_LEAN
    try:
        legacy_results, legacy_totals = run_variant(contexts, lean=False)
        lean_results, lean_totals = run_variant(contexts, lean=True)
    finally:
        config.PROMPT_EXAMPLES_LEAN = original_setting

    for context, legacy, lean in zip(contexts, legacy_results, lean_results):
        legacy_deals = legacy.get("deals", [])
        lean_deals = lean.get("deals", [])
        for index in range(max(len(legacy_deals), len(lean_deals))):
            old_deal = legacy_deals[index] if index < len(legacy_deals) else {}
            new_deal = lean_deals[index] if index < len(lean_deals) else {}
            diff = {
                label: {
                    "legacy": old_deal.get(field),
                    "lean": new_deal.get(field),
                }
                for label, field in DISPLAY_FIELDS
                if old_deal.get(field) != new_deal.get(field)
            }
            print(json.dumps({
                "context_id": context["context_id"],
                "deal": index + 1,
                "diff": diff,
            }, ensure_ascii=False))

    print(json.dumps({
        "legacy": legacy_totals,
        "lean": lean_totals,
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chat_file", type=Path)
    arguments = parser.parse_args()
    compare(arguments.chat_file)


if __name__ == "__main__":
    main()
