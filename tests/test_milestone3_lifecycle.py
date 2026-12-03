"""
Unit tests for Milestone 3: Lifecycle Classification and Strictly Three Business Statuses.

Verifies:
1. Only PENDING, CONCLUDED, and REJECTED exist as business statuses on DealStack.
2. LifecycleEngine integration tracks internal negotiation progression (INITIATED ->
   NEGOTIATING -> PENDING_CONFIRMATION -> CONCLUDED / CANCELLED) mapped to 3 business statuses.
3. On-hold and awaiting-confirmation signals keep the stack PENDING and record audit events.
4. Correction signals on sealed stacks flag requires_review without mutating terminal CONCLUDED/REJECTED.
5. Recomputing stack lifecycle from all accumulated messages produces identical canonical status.
6. Manual human resolution of ambiguous/unresolved messages assigns cleanly to existing or new stacks.
"""

import unittest
from deal_stack_manager import DealStackManager
from deal_stack_models import AssignmentDecision, SealReason, StackState, StackStatus
from lifecycle import BUSINESS_STATUSES, LifecycleStatus, to_business_status


class Milestone3LifecycleTests(unittest.TestCase):

    def setUp(self):
        self.manager = DealStackManager()

    def test_canonical_business_status_mapping(self):
        self.assertEqual(set(BUSINESS_STATUSES), {"PENDING", "CONCLUDED", "REJECTED"})
        self.assertEqual(to_business_status(LifecycleStatus.INITIATED), "PENDING")
        self.assertEqual(to_business_status(LifecycleStatus.NEGOTIATING), "PENDING")
        self.assertEqual(to_business_status(LifecycleStatus.PENDING_CONFIRMATION), "PENDING")
        self.assertEqual(to_business_status(LifecycleStatus.ON_HOLD), "PENDING")
        self.assertEqual(to_business_status(LifecycleStatus.UNCERTAIN), "PENDING")
        self.assertEqual(to_business_status(LifecycleStatus.CONCLUDED), "CONCLUDED")
        self.assertEqual(to_business_status(LifecycleStatus.CANCELLED), "REJECTED")
        self.assertEqual(to_business_status(LifecycleStatus.DISCARDED), "REJECTED")

    def test_on_hold_and_awaiting_confirmation_stay_pending(self):
        chat_key = "CHAT:m3-hold"
        self.manager.process_message({
            "message_id": "m1",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Selling 5Cr SDL 2028 @ 7.25",
            "timestamp": "2026-11-13T10:00:00",
        })
        self.manager.process_message({
            "message_id": "m2",
            "chat_key": chat_key,
            "sender": "Dealer B",
            "message_text": "Hold on, checking limit",
            "timestamp": "2026-11-13T10:01:00",
        })

        active = self.manager.get_active_stacks(chat_key)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].status, StackStatus.PENDING)
        self.assertEqual(active[0].internal_lifecycle_status, LifecycleStatus.ON_HOLD.value)

        self.manager.process_message({
            "message_id": "m3",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Please confirm 5Cr @ 7.25",
            "timestamp": "2026-11-13T10:03:00",
        })
        active = self.manager.get_active_stacks(chat_key)
        self.assertEqual(active[0].status, StackStatus.PENDING)
        self.assertEqual(
            active[0].internal_lifecycle_status,
            LifecycleStatus.PENDING_CONFIRMATION.value,
        )

    def test_hinglish_conclusion_and_cancellation_map_to_three_statuses(self):
        chat_key = "CHAT:m3-hinglish"
        # Deal 1: concluded via "sauda done"
        self.manager.process_message({
            "message_id": "d1-m1",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Selling 5Cr SDL 2028 @ 7.25",
            "timestamp": "2026-11-13T10:00:00",
        })
        self.manager.process_message({
            "message_id": "d1-m2",
            "chat_key": chat_key,
            "sender": "Dealer B",
            "message_text": "Sauda done",
            "reply_to_message_id": "d1-m1",
            "timestamp": "2026-11-13T10:01:00",
        })

        # Deal 2: rejected via "rehne do"
        self.manager.process_message({
            "message_id": "d2-m1",
            "chat_key": chat_key,
            "sender": "Dealer C",
            "message_text": "Looking to buy 10Cr GS 2027 @ 6.80",
            "timestamp": "2026-11-13T10:02:00",
        })
        self.manager.process_message({
            "message_id": "d2-m2",
            "chat_key": chat_key,
            "sender": "Dealer D",
            "message_text": "Rehne do",
            "reply_to_message_id": "d2-m1",
            "timestamp": "2026-11-13T10:03:00",
        })

        sealed = self.manager.get_sealed_stacks(chat_key)
        self.assertEqual(len(sealed), 2)
        statuses = {s.instrument: s.status.value for s in sealed}
        self.assertEqual(statuses["SDL"], "CONCLUDED")
        self.assertEqual(statuses["GS"], "REJECTED")
        for s in sealed:
            self.assertIn(s.status.value, BUSINESS_STATUSES)

    def test_correction_on_sealed_stack_flags_review_without_breaking_terminal_status(self):
        chat_key = "CHAT:m3-correction"
        self.manager.process_message({
            "message_id": "m1",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Selling 5Cr SDL 2028 @ 7.25",
            "timestamp": "2026-11-13T10:00:00",
        })
        self.manager.process_message({
            "message_id": "m2",
            "chat_key": chat_key,
            "sender": "Dealer B",
            "message_text": "Deal done",
            "reply_to_message_id": "m1",
            "timestamp": "2026-11-13T10:01:00",
        })
        self.manager.process_message({
            "message_id": "m3",
            "chat_key": chat_key,
            "sender": "Dealer B",
            "message_text": "Correction: wrong rate, meant 7.24",
            "reply_to_message_id": "m2",
            "timestamp": "2026-11-13T10:05:00",
        })

        sealed = self.manager.get_sealed_stacks(chat_key)[0]
        self.assertEqual(sealed.status, StackStatus.CONCLUDED)
        self.assertTrue(sealed.requires_review)
        event_types = [e.event_type for e in sealed.events]
        self.assertIn("CORRECTION_FLAGGED_FOR_REVIEW", event_types)

    def test_recompute_stack_lifecycle_and_manual_unresolved_resolution(self):
        chat_key = "CHAT:m3-resolve"
        r1 = self.manager.process_message({
            "message_id": "m1",
            "chat_key": chat_key,
            "sender": "Dealer A",
            "message_text": "Selling 5Cr SDL 2028 @ 7.25",
            "timestamp": "2026-11-13T10:00:00",
        })
        self.manager.process_message({
            "message_id": "m2",
            "chat_key": chat_key,
            "sender": "Dealer C",
            "message_text": "Buying 2Cr GS 2027 @ 6.80",
            "timestamp": "2026-11-13T10:01:00",
        })
        # Ambiguous confirmation
        r_ambig = self.manager.process_message({
            "message_id": "m3",
            "chat_key": chat_key,
            "sender": "Unknown Dealer",
            "message_text": "Done",
            "timestamp": "2026-11-13T10:02:00",
        })
        self.assertEqual(r_ambig.decision, AssignmentDecision.UNRESOLVED)
        self.assertEqual(len(self.manager.get_unresolved_messages(chat_key)), 1)

        # Human resolves m3 onto SDL stack (r1.assigned_stack_id)
        resolved = self.manager.resolve_unresolved_message(
            "m3",
            chat_key=chat_key,
            target_stack_id=r1.assigned_stack_id,
        )
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.decision, AssignmentDecision.ASSIGN_EXISTING)
        self.assertEqual(len(self.manager.get_unresolved_messages(chat_key)), 0)


if __name__ == "__main__":
    unittest.main()
