"""Автоматические тесты модели, математики и сред.

Запуск: python -m unittest tests -v   (или python tests.py)
"""
import unittest

import analysis as A
import contract as C
import wreath as W


class ContractTransitionsTest(unittest.TestCase):
    def test_deposit(self):
        s = C.transition(C.DEPOSIT, C.S0)
        self.assertEqual(s, C.State(C.DEPOSITED, 0, frozenset()))

    def test_first_signature(self):
        d = C.transition(C.DEPOSIT, C.S0)
        s = C.transition("ApproveA", d)
        self.assertEqual(s.q, C.PENDING)
        self.assertEqual(s.k, frozenset({"A"}))

    def test_second_unique_signature(self):
        d = C.transition(C.DEPOSIT, C.S0)
        p = C.transition("ApproveA", d)
        s = C.transition("ApproveB", p)
        self.assertEqual(s.q, C.APPROVED)
        self.assertEqual(s.k, frozenset({"A", "B"}))

    def test_repeated_signature_ignored(self):
        d = C.transition(C.DEPOSIT, C.S0)
        p = C.transition("ApproveA", d)
        s = C.transition("ApproveA", p)
        self.assertEqual(s, p)

    def test_deadline_reached(self):
        d = C.transition(C.DEPOSIT, C.S0)
        s = C.transition(C.DEADLINE, d)
        self.assertEqual(s.q, C.DEPOSITED)
        self.assertEqual(s.d, 1)

    def test_refund_before_deadline_noop(self):
        d = C.transition(C.DEPOSIT, C.S0)
        s = C.transition(C.CLAIM_REFUND, d)
        self.assertEqual(s, d)

    def test_refund_after_deadline(self):
        d = C.transition(C.DEPOSIT, C.S0)
        dl = C.transition(C.DEADLINE, d)
        s = C.transition(C.CLAIM_REFUND, dl)
        self.assertEqual(s.q, C.REFUNDED)

    def test_repeated_refund_noop(self):
        d = C.transition(C.DEPOSIT, C.S0)
        dl = C.transition(C.DEADLINE, d)
        r = C.transition(C.CLAIM_REFUND, dl)
        self.assertEqual(C.transition(C.CLAIM_REFUND, r), r)

    def test_approval_after_deadline_allowed(self):
        # дедлайн включает возврат, но НЕ закрывает голосование (постановка)
        d = C.transition(C.DEPOSIT, C.S0)
        p = C.transition("ApproveA", d)
        pl = C.transition(C.DEADLINE, p)
        self.assertEqual(pl.d, 1)
        s = C.transition("ApproveB", pl)
        self.assertEqual(s.q, C.APPROVED)
        self.assertEqual(s.d, 1)

    def test_events_after_final_unchanged(self):
        d = C.transition(C.DEPOSIT, C.S0)
        p = C.transition("ApproveA", d)
        appr = C.transition("ApproveB", p)
        dl = C.transition(C.DEADLINE, d)
        ref = C.transition(C.CLAIM_REFUND, dl)
        for ev in C.EVENTS:
            self.assertEqual(C.transition(ev, appr), appr)
            self.assertEqual(C.transition(ev, ref), ref)


class StateValidationTest(unittest.TestCase):
    def test_invalid_stage_raises(self):
        with self.assertRaises(ValueError):
            C.State("Bad", 0, frozenset())

    def test_invalid_deadline_raises(self):
        with self.assertRaises(ValueError):
            C.State(C.IDLE, 2, frozenset())

    def test_invalid_signer_raises(self):
        with self.assertRaises(ValueError):
            C.State(C.IDLE, 0, frozenset({"X"}))

    def test_valid_states_ok(self):
        C.State(C.IDLE, 0, frozenset())
        C.State(C.PENDING, 1, frozenset({"A", "B"}))


class ModelTest(unittest.TestCase):
    def test_probs_sum_to_one(self):
        for q, a in [(0, 0), (0, 1), (1, 0), (1, 1), (0.5, 0.5), (0.3, 0.6)]:
            self.assertAlmostEqual(sum(A.outcome_probs(q, a)), 1.0)

    def test_probs_formula(self):
        self.assertEqual(A.outcome_probs(0.5, 0.5), (0.5, 0.25, 0.25))
        self.assertEqual(A.outcome_probs(0.3, 0.6),
                         (0.3, 0.7 * 0.6, 0.7 * 0.4))

    def test_boundary_values(self):
        self.assertEqual(A.outcome_probs(0, 0.5), (0, 0.5, 0.5))
        self.assertEqual(A.outcome_probs(1, 0.5), (1, 0, 0))

    def test_invalid_q_raises(self):
        with self.assertRaises(ValueError):
            A.outcome_probs(1.5, 0.5)
        with self.assertRaises(ValueError):
            A.outcome_probs(-0.1, 0.5)
        with self.assertRaises(ValueError):
            A.outcome_probs(0.5, 1.1)

    def test_money_expectation(self):
        self.assertEqual(A.money_expectation(0.5, 0.5, R=1), (0.25, 0.5, 0.25))
        eb, ep, ev = A.money_expectation(0.5, 0.5, R=2)
        self.assertAlmostEqual(eb + ep + ev, 2.0)

    def test_characteristic_function_l2(self):
        self.assertAlmostEqual(A.l2_norm(A.characteristic_function()), 1.0)


class EnvironmentTest(unittest.TestCase):
    def test_reachable_state_count(self):
        self.assertEqual(len(C.reachable_states()), 19)

    def test_final_state_count(self):
        self.assertEqual(len(C.final_states()), 10)

    def test_finals_are_final_stages(self):
        self.assertTrue(all(s.q in C.FINAL_STAGES for s in C.final_states()))

    def test_critical_environments(self):
        expected = {"success": False, "timeout-refund": False,
                    "no-founder-acts": True, "one-vote-stuck": True,
                    "duplicate": True}
        for name, env in W.environments().items():
            self.assertEqual(W.analyze_env(env)["critical"], expected[name], name)

    def test_env_trace_no_duplicate_terminal(self):
        # timeout-refund: ровно 4 события, без лишнего дубля в конце
        env = W.environments()["timeout-refund"]
        trace = W.env_trace(env)
        events = [ev for ev, _ in trace]
        self.assertEqual(events, [C.DEPOSIT, "ApproveA", C.DEADLINE, C.CLAIM_REFUND])
        # применение всех событий из s0 ведёт в финальное состояние
        s = C.S0
        for ev, _ in trace:
            s = C.transition(ev, s)
        self.assertIn(s.q, C.FINAL_STAGES)

    def test_env_trace_success(self):
        env = W.environments()["success"]
        events = [ev for ev, _ in W.env_trace(env)]
        self.assertEqual(events, [C.DEPOSIT, "ApproveA", "ApproveB"])


class InvariantTest(unittest.TestCase):
    def test_money_conservation(self):
        # для всех не-Idle достижимых состояний B + P + V = R
        for s in C.reachable_states():
            if s.q == C.IDLE:
                self.assertEqual(sum(C.money(s.q)), 0)
            else:
                self.assertEqual(sum(C.money(s.q)), 1)

    def test_final_states_stable(self):
        for s in C.final_states():
            for ev in C.EVENTS:
                self.assertEqual(C.transition(ev, s), s)


if __name__ == "__main__":
    unittest.main(verbosity=2)