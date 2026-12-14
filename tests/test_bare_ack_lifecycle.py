import unittest
from pathlib import Path

from bond_trade_extractor.deal_stack_manager import DealStackManager
from bond_trade_extractor.deal_stack_models import AssignmentDecision, StackState, StackStatus
from bond_trade_extractor.lifecycle import LifecycleEventType, classify_message_lifecycle_event
from scripts.prototype.whatsapp_pipeline import (
    clean_messages,
    message_to_manager_payload,
    parse_whatsapp_export,
)


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "testFiles"


class BareAcknowledgementLifecycleTests(unittest.TestCase):
    def _process_fixture(self, name):
        manager = DealStackManager()
        chat_key = f"CHAT:{name}"
        messages = clean_messages(
            parse_whatsapp_export(str(FIXTURE_DIR / name), chat_key)
        )
        results = []
        for message in messages:
            result = manager.process_message(
                message_to_manager_payload(message),
                chat_key=chat_key,
            )
            stack = manager.get_stack(result.assigned_stack_id) if result.assigned_stack_id else None
            results.append((
                message,
                result,
                stack.status if stack else None,
                stack.stack_state if stack else None,
            ))
        return manager, chat_key, results

    def test_multiple_deals_conclude_and_keep_sealed_acknowledgements(self):
        manager, chat_key, results = self._process_fixture("chat_multiple_deals.txt")

        stacks = manager.get_all_stacks(chat_key)
        self.assertEqual(len(stacks), 2)
        self.assertTrue(
            all(
                stack.status == StackStatus.CONCLUDED
                and stack.stack_state == StackState.SEALED
                for stack in stacks
            )
        )

        trailing_acknowledgements = [
            (message, result)
            for message, result, _, _ in results
            if message.text.casefold() == "done"
            and message.ts.minute in (1, 30)
            and message.ts.second in (30,)
        ]
        self.assertEqual(len(trailing_acknowledgements), 2)
        for message, result in trailing_acknowledgements:
            self.assertEqual(result.decision, AssignmentDecision.ASSIGN_EXISTING)
            stack = manager.get_stack(result.assigned_stack_id)
            self.assertIsNotNone(stack)
            self.assertIn(
                "MESSAGE_APPENDED_TO_SEALED_STACK",
                [event.event_type for event in stack.events if event.message_id == message.message_id],
            )
            self.assertEqual(stack.status, StackStatus.CONCLUDED)

    def test_ambiguous_chat_does_not_conclude(self):
        manager, chat_key, _ = self._process_fixture("chat_ambiguous.txt")
        self.assertFalse(
            any(stack.status == StackStatus.CONCLUDED for stack in manager.get_all_stacks(chat_key))
        )

    def test_single_deal_fixture_keeps_same_side_bare_done_pending(self):
        _, _, results = self._process_fixture("chat_single_deal.txt")
        done_state = next(
            (status, state)
            for message, _, status, state in results
            if message.text.casefold() == "done"
        )
        self.assertEqual(done_state, (StackStatus.PENDING, StackState.ACTIVE))

    def test_two_sided_bare_done_concludes(self):
        manager = DealStackManager()
        chat_key = "CHAT:two-sided-done"
        manager.process_message({
            "message_id": "quote",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Selling 5Cr SDL 2028 @ 7.25",
            "timestamp": "2026-11-03T10:00:00",
        })
        result = manager.process_message({
            "message_id": "acceptance",
            "chat_key": chat_key,
            "sender": "Dealer B",
            "message_text": "done",
            "timestamp": "2026-11-03T10:01:00",
        })

        self.assertEqual(result.decision, AssignmentDecision.ASSIGN_EXISTING)
        stack = manager.get_stack(result.assigned_stack_id)
        self.assertEqual(stack.status, StackStatus.CONCLUDED)
        self.assertEqual(stack.stack_state, StackState.SEALED)

    def test_one_sided_done_without_quote_stays_pending(self):
        manager = DealStackManager()
        chat_key = "CHAT:one-sided-done"
        manager.process_message({
            "message_id": "opening",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Selling 5Cr SDL 2028",
            "timestamp": "2026-11-03T10:00:00",
        })
        manager.process_message({
            "message_id": "one-sided-ack",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "done",
            "timestamp": "2026-11-03T10:01:00",
        })

        stack = manager.get_all_stacks(chat_key)[0]
        self.assertEqual(stack.status, StackStatus.PENDING)
        self.assertEqual(stack.stack_state, StackState.ACTIVE)

    def test_one_sided_done_then_cancellation_rejects(self):
        manager = DealStackManager()
        chat_key = "CHAT:done-then-cancel"
        manager.process_message({
            "message_id": "quote",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Selling 5Cr SDL 2028 @ 7.25",
            "timestamp": "2026-11-03T10:00:00",
        })
        manager.process_message({
            "message_id": "one-sided-ack",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "done",
            "timestamp": "2026-11-03T10:01:00",
        })
        result = manager.process_message({
            "message_id": "cancel",
            "chat_key": chat_key,
            "sender": "Dealer B",
            "message_text": "sorry cancel",
            "timestamp": "2026-11-03T10:02:00",
        })

        self.assertEqual(result.decision, AssignmentDecision.ASSIGN_EXISTING)
        stack = manager.get_stack(result.assigned_stack_id)
        self.assertEqual(stack.status, StackStatus.REJECTED)
        self.assertEqual(stack.stack_state, StackState.SEALED)

    def test_bare_ack_without_stack_is_noise(self):
        result = DealStackManager().process_message({
            "message_id": "orphan-ack",
            "chat_key": "CHAT:no-stack",
            "sender": "Dealer A",
            "message_text": "done",
            "timestamp": "2026-11-03T10:00:00",
        })
        self.assertEqual(result.decision, AssignmentDecision.NOISE_EXCLUDED)

    def test_bare_ack_words_need_context_to_be_confirmation(self):
        for acknowledgement in ("done", "ok done", "confirmed", "deal", "sauda done"):
            with self.subTest(acknowledgement=acknowledgement):
                event = classify_message_lifecycle_event(
                    acknowledgement,
                    has_trade_terms=True,
                )
                self.assertEqual(event.event_type, LifecycleEventType.AMBIGUOUS)


if __name__ == "__main__":
    unittest.main()
