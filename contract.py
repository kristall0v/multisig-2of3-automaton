"""Автомат-определитель смарт-контракта «общий счёт 2-из-3».

A = <I, S, pi, s0, F>: I — входы, S — состояния (q, d, k), pi — переходы,
s0 — начальное, F — финальные. Деньги (B, P, V) — функция этапа q.

Семантика дедлайна (согласовано с постановкой):
  * DeadlineReached лишь включает право на возврат (d: 0 -> 1);
  * сам по себе дедлайн НЕ закрывает голосование: подписи Approve_i после
    дедлайна по-прежнему учитываются, пока не набраны 2 из 3;
  * возврат происходит только по отдельному событию ClaimRefund при d == 1.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

DEPOSIT = "Deposit"
DEADLINE = "DeadlineReached"
CLAIM_REFUND = "ClaimRefund"
WAIT = "Wait"
INVALID = "Invalid"

EVENTS = [DEPOSIT, "ApproveA", "ApproveB", "ApproveC",
          DEADLINE, CLAIM_REFUND, WAIT, INVALID]

FOUNDERS = ("A", "B", "C")
FOUNDER_SET = set(FOUNDERS)
APPROVE = {f"Approve{f}" for f in FOUNDERS}

IDLE = "Idle"
DEPOSITED = "Deposited"
PENDING = "Pending"
APPROVED = "Approved"
REFUNDED = "Refunded"

STAGES = [IDLE, DEPOSITED, PENDING, APPROVED, REFUNDED]
STAGE_SET = set(STAGES)
FINAL_STAGES = {APPROVED, REFUNDED}


@dataclass(frozen=True, order=True)
class State:
    q: str
    d: int
    k: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        if self.q not in STAGE_SET:
            raise ValueError(f"invalid stage: {self.q!r}")
        if self.d not in (0, 1):
            raise ValueError(f"invalid deadline flag: {self.d!r}")
        if not self.k.issubset(FOUNDER_SET):
            raise ValueError(f"invalid signers: {self.k!r}")

    def __str__(self) -> str:
        return f"({self.q}, d={self.d}, k={{{','.join(sorted(self.k))}}})"


def money(q, R=1):
    if q == IDLE:
        return (0, 0, 0)
    if q in (DEPOSITED, PENDING):
        return (R, 0, 0)
    if q == APPROVED:
        return (0, R, 0)
    if q == REFUNDED:
        return (0, 0, R)
    raise ValueError(q)


S0 = State(IDLE, 0, frozenset())


def transition(event, s):
    q, d, k = s.q, s.d, s.k
    if q in FINAL_STAGES or event in (WAIT, INVALID):
        return s
    if event == DEPOSIT:
        return State(DEPOSITED, 0, frozenset()) if q == IDLE else s
    if event == DEADLINE:
        return State(q, 1, k) if q in (DEPOSITED, PENDING) and d == 0 else s
    if event == CLAIM_REFUND:
        return State(REFUNDED, 1, k) if q in (DEPOSITED, PENDING) and d == 1 else s
    if event in APPROVE:
        f = event[len("Approve"):]
        if q not in (DEPOSITED, PENDING) or f in k:
            return s
        k2 = frozenset(k | {f})
        return State(APPROVED, d, k2) if len(k2) >= 2 else State(PENDING, d, k2)
    return s


def reachable_states(start=S0, events=EVENTS):
    seen = {start}
    stack = [start]
    while stack:
        s = stack.pop()
        for e in events:
            ns = transition(e, s)
            if ns not in seen:
                seen.add(ns)
                stack.append(ns)
    return seen


def final_states(start=S0, events=EVENTS):
    return frozenset(s for s in reachable_states(start, events)
                     if s.q in FINAL_STAGES)


FINAL = final_states()


def build_graph(start=S0, events=EVENTS):
    reach = reachable_states(start, events)
    return {s: {e: transition(e, s) for e in events} for s in reach}