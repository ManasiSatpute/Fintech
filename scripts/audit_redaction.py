"""Report residual sensitive-pattern counts in the exact model input snippets."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Pattern, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bond_trade_extractor import config
from bond_trade_extractor import pipeline


_MESSAGE_HEADER = re.compile(
    r"^#(?P<number>\d+)\s+\[[^\]]+\]\s+[^:]*:\s?(?P<body>.*)$"
)
_PATTERNS = {
    "phone_numbers": re.compile(
        r"(?<![A-Z0-9])\+?\d(?:[\d ()-]{5,}\d)(?![A-Z0-9])",
        re.IGNORECASE,
    ),
    "emails": re.compile(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        re.IGNORECASE,
    ),
    "urls": re.compile(
        r"(?<![@\w])(?:https?://|www\.)\S+|"
        r"(?<![@\w])(?:[A-Z0-9-]+\.)+[A-Z]{2,}(?:/\S*)?",
        re.IGNORECASE,
    ),
    "mentions": re.compile(r"(?<![\w.+-])@[\w.-]+", re.UNICODE),
}
_DATE_PATTERN = re.compile(
    r"\b(?:19|20|21)\d{2}[-/.]\d{1,2}[-/.]\d{1,4}\b"
    r"|\b\d{1,2}[-/.]\d{1,2}[-/.](?:\d{2}|\d{4})\b"
    r"|\b(?:19|20|21)\d{2}\b"
)


def _message_sections(snippet: str) -> List[Tuple[int, str]]:
    sections: List[Tuple[int, List[str]]] = []
    for line in snippet.splitlines():
        match = _MESSAGE_HEADER.match(line)
        if match:
            sections.append((
                int(match.group("number")),
                [match.group(0)],
            ))
        elif line.startswith("    ") and sections:
            sections[-1][1].append(line[4:])
    return [
        (number, "\n".join(lines))
        for number, lines in sections
    ]


def _count_pattern(
    sections: Sequence[Tuple[int, str]],
    pattern: Pattern[str],
    exclude_dates: bool = False,
) -> Dict[str, object]:
    count = 0
    message_numbers = []
    for number, text in sections:
        matches = list(pattern.finditer(text))
        if exclude_dates:
            matches = [
                match
                for match in matches
                if not _DATE_PATTERN.fullmatch(match.group(0).strip())
            ]
        if matches:
            count += len(matches)
            message_numbers.append(number)
    return {"count": count, "message_numbers": message_numbers}


def _count_sender_names(
    sections: Sequence[Tuple[int, str]],
    sender_names: Iterable[str],
) -> Dict[str, object]:
    patterns = [
        re.compile(
            rf"(?<!\w){re.escape(name.strip())}(?!\w)",
            re.IGNORECASE,
        )
        for name in sorted(
            {name.strip() for name in sender_names if name.strip()},
            key=len,
            reverse=True,
        )
    ]
    count = 0
    message_numbers = []
    for number, text in sections:
        matches = [
            match
            for pattern in patterns
            for match in pattern.finditer(text)
        ]
        if matches:
            count += len(matches)
            message_numbers.append(number)
    return {"count": count, "message_numbers": message_numbers}


def audit_snippet(
    snippet: str,
    sender_names: Iterable[str] = (),
    include_sender_names: bool = False,
) -> Dict[str, object]:
    sections = _message_sections(snippet)
    report: Dict[str, object] = {
        name: _count_pattern(
            sections,
            pattern,
            exclude_dates=name == "phone_numbers",
        )
        for name, pattern in _PATTERNS.items()
    }
    if include_sender_names:
        report["sender_names"] = _count_sender_names(
            sections,
            sender_names,
        )
    return report


def audit_chat_file(chat_file: Path) -> List[Dict[str, object]]:
    messages = pipeline.parse_raw_chat_content(
        chat_file.read_text(encoding="utf-8-sig"),
        chat_file.stem,
    )
    contexts = pipeline.group_into_trade_contexts(messages)
    contexts.sort(key=lambda context: context["start"])
    if config.MAX_CONTEXTS is not None:
        contexts = contexts[:config.MAX_CONTEXTS]

    reports = []
    for index, context in enumerate(contexts, start=1):
        sender_names = [
            message.get("sender", "")
            for message in context["messages"]
            if message.get("sender")
        ]
        if context["chat_type"] == "PRIVATE" and context["chat_name"]:
            sender_names.append(context["chat_name"])
        reports.append({
            "context_number": index,
            **audit_snippet(
                context["snippet_text"],
                sender_names=sender_names,
                include_sender_names=not config.MASK_PERSON_NAMES,
            ),
        })
    return reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chat_file", type=Path)
    arguments = parser.parse_args()
    reports = audit_chat_file(arguments.chat_file)
    print(json.dumps({"contexts": len(reports), "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
