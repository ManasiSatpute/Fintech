"""Build validated extraction contexts from deal stacks."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Tuple

from .deal_stack_manager import DealStackManager
from .pipeline import format_context_snippet, has_trade_signal


def build_contexts_from_stacks(
    parsed_messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    manager = DealStackManager()
    chat_keys: set[str] = set()

    for message_index, message in enumerate(parsed_messages):
        chat_key = message.get("chat_key") or "default"
        chat_keys.add(str(chat_key))
        manager.process_message(
            {
                **message,
                "chat_key": str(chat_key),
                "message_id": message.get("message_id")
                or f"message-{message_index}",
                "sender": message.get("sender") or "SYSTEM",
                "message_text": message.get("message_text") or "",
                "timestamp": (
                    message["dt"].isoformat()
                    if hasattr(message.get("dt"), "isoformat")
                    else str(message.get("timestamp") or "")
                ),
            },
            chat_key=str(chat_key),
        )

    contexts: List[Dict[str, Any]] = []
    for chat_key in sorted(chat_keys):
        manager.snapshot_batch_end(chat_key=chat_key)
        stacks = manager.get_all_stacks(chat_key)
        stacks.sort(
            key=lambda stack: (
                min(
                    (
                        message.timestamp
                        for message in stack.messages
                    ),
                    default=stack.opened_at,
                ),
                stack.stack_id,
            )
        )
        for stack in stacks:
            stack_messages: List[Dict[str, Any]] = []
            message_indices: List[int] = []
            for stack_message in stack.messages:
                for index, parsed in enumerate(parsed_messages):
                    if parsed.get("message_id") == stack_message.message_id:
                        stack_messages.append(parsed)
                        message_indices.append(index)
                        break
            stack_messages.sort(
                key=lambda message: (
                    message["dt"],
                    parsed_messages.index(message),
                )
            )
            if not stack_messages:
                continue

            group_name = (
                stack_messages[0].get("chat_name")
                or stack_messages[0].get("group_name")
                or chat_key
            )
            privacy_map: Dict[str, str] = {}
            snippet_text, message_number_map = format_context_snippet(
                stack_messages,
                str(group_name),
                privacy_map,
            )
            message_ids = [
                message.get("message_id")
                for message in stack_messages
                if message.get("message_id")
            ]
            context = {
                "context_id": str(uuid.uuid4()),
                "chat_key": chat_key,
                "chat_name": str(group_name),
                "chat_type": stack_messages[0].get("chat_type", ""),
                "message_ids": message_ids,
                "start": min(message["dt"] for message in stack_messages).isoformat(),
                "end": max(message["dt"] for message in stack_messages).isoformat(),
                "reply_linked_count": sum(
                    bool(message.get("replying_to"))
                    for message in stack_messages
                ),
                "unresolved_replies": [],
                "group_name": str(group_name),
                "messages": stack_messages,
                "message_indices": message_indices,
                "snippet_text": snippet_text,
                "privacy_map": privacy_map,
                "message_number_map": message_number_map,
                "relevance_score": sum(
                    1 for message in stack_messages if has_trade_signal([message])
                ),
                "stack_id": stack.stack_id,
                "stack_status_hint": stack.status.value,
                "stack_events": [
                    {
                        "event_type": event.event_type,
                        "message_id": event.message_id,
                        "evidence": event.evidence,
                    }
                    for event in stack.events
                ],
                "assignment_confidence": stack.matching_confidence,
            }
            contexts.append(context)

    contexts.sort(key=lambda context: (context["start"], context["context_id"]))
    unassigned_messages: List[Dict[str, Any]] = []
    seen_unresolved: set[str] = set()
    for chat_key in sorted(chat_keys):
        for unresolved in manager.get_unresolved_messages(chat_key):
            message_id = unresolved.get("message_id")
            if not message_id or message_id in seen_unresolved:
                continue
            seen_unresolved.add(str(message_id))
            unassigned_messages.append({
                "id": str(message_id),
                "sender": unresolved.get("sender"),
                "time": unresolved.get("timestamp"),
                "text": unresolved.get("message_text"),
                "candidate_stack_ids": [
                    candidate.get("stack_id")
                    for candidate in unresolved.get("candidate_matches", [])
                    if candidate.get("stack_id")
                ],
            })

    unassigned_messages.sort(
        key=lambda item: (str(item.get("time") or ""), str(item["id"]))
    )
    return contexts, unassigned_messages
