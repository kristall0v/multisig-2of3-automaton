"""Вероятностный анализ (q, a)-модели и дендрограмма.

Исходы: оплата q, возврат (1-q)a, блокировка (1-q)(1-a); сумма = 1.
"""
from __future__ import annotations

import math
import random

import contract as C


def outcome_probs(q, a):
    for name, v in (("q", q), ("a", a)):
        if not 0 <= v <= 1:
            raise ValueError(f"{name} must be in [0, 1], got {v!r}")
    return q, (1 - q) * a, (1 - q) * (1 - a)


def money_expectation(q, a, R=1):
    pp, pr, pb = outcome_probs(q, a)
    return pb * R, pp * R, pr * R


def dendrogram_code(q=0.5, a=0.5):
    pp, pr, pb = outcome_probs(q, a)
    return [
        {"code": "1", "prob": pp, "outcome": "оплата"},
        {"code": "01", "prob": pr, "outcome": "возврат"},
        {"code": "00", "prob": pb, "outcome": "блокировка"},
    ]


def characteristic_function(q=0.5, a=0.5):
    return [math.sqrt(l["prob"]) for l in dendrogram_code(q, a)]


def l2_norm(seq):
    return math.sqrt(sum(x * x for x in seq))


def monte_carlo(trials=40000, p_d=0.3, a=0.6, R=1, seed=1):
    """Монте-Карло механизма голосования (независимый от (q, a)-формул).

    Моделирует: депозит; до срока случайные неповторяющиеся подписи, с
    вероятностью p_d наступает срок; после срока с вероятностью a — возврат,
    иначе блокировка. q здесь НЕ параметр симуляции: q — экзогенная вероятность
    оплаты в аналитической модели. Поэтому Монте-Карло не подтверждает P_pay;
    оно проверяет механизм голосования и следствие модели (1-q)a, (1-q)(1-a):
    на исходе «не оплата» возврат/блокировка делятся как a : (1-a).
    """
    rng = random.Random(seed)
    pay = refund = blocked = 0
    for _ in range(trials):
        s = C.transition(C.DEPOSIT, C.S0)
        while s.q not in C.FINAL_STAGES:
            if s.d == 0:
                if rng.random() < p_d:
                    s = C.transition(C.DEADLINE, s)
                    continue
                f = rng.choice(C.FOUNDERS)
                s = C.transition("Approve" + f, s)
            elif rng.random() < a:
                s = C.transition(C.CLAIM_REFUND, s)
                break
            else:
                blocked += 1
                break
        if s.q == C.APPROVED:
            pay += 1
        elif s.q == C.REFUNDED:
            refund += 1
    n = trials
    emp_pay, emp_ref, emp_bl = pay / n, refund / n, blocked / n
    nonpay = emp_ref + emp_bl
    return {
        "empirical": {"P_pay": emp_pay, "P_ref": emp_ref, "P_bl": emp_bl,
                      "E[B]": emp_bl * R, "E[P]": emp_pay * R, "E[V]": emp_ref * R},
        "model_checks": {
            "sum_P": emp_pay + emp_ref + emp_bl,
            "P_ref_pred": nonpay * a, "P_ref_emp": emp_ref,
            "P_bl_pred": nonpay * (1 - a), "P_bl_emp": emp_bl,
            "refund_share_emp": emp_ref / nonpay if nonpay else float("nan"),
            "refund_share_model": a,
        },
    }