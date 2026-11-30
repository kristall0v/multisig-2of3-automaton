"""Сплетение контракта со средой E = <Q, eta, lambda, e0>.

H(e, s) = (eta(e), pi(lambda(e), s)). Критический подавтомат — стоковая
компонента сплетения без финальных состояний (B > 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

import contract as C


@dataclass(frozen=True)
class Environment:
    name: str
    eta: dict
    lam: dict
    e0: str


def _env(name, steps, e0="e0"):
    eta = {src: nxt for src, (_, nxt) in steps.items()}
    lam = {src: ev for src, (ev, _) in steps.items()}
    return Environment(name, eta, lam, e0)


def environments():
    return {
        "success": _env("success", {
            "e0": (C.DEPOSIT, "e1"), "e1": ("ApproveA", "e2"),
            "e2": ("ApproveB", "e3"), "e3": (C.WAIT, "e3")}),
        "timeout-refund": _env("timeout-refund", {
            "e0": (C.DEPOSIT, "e1"), "e1": ("ApproveA", "e2"),
            "e2": (C.DEADLINE, "e3"), "e3": (C.CLAIM_REFUND, "e3")}),
        "no-founder-acts": _env("no-founder-acts", {
            "e0": (C.DEPOSIT, "e1"), "e1": (C.WAIT, "e1")}),
        "one-vote-stuck": _env("one-vote-stuck", {
            "e0": (C.DEPOSIT, "e1"), "e1": ("ApproveA", "e2"),
            "e2": (C.WAIT, "e2")}),
        "duplicate": _env("duplicate", {
            "e0": (C.DEPOSIT, "e1"), "e1": ("ApproveA", "e2"),
            "e2": ("ApproveA", "e2")}),
    }


def wreath_graph(env):
    g = {}
    start = (env.e0, C.S0)
    seen = {start}
    stack = [start]
    while stack:
        e, s = stack.pop()
        npair = (env.eta[e], C.transition(env.lam[e], s))
        g[(e, s)] = npair
        if npair not in seen:
            seen.add(npair)
            stack.append(npair)
    return g


def sink_sccs(g):
    G = nx.DiGraph()
    for u, v in g.items():
        G.add_edge(u, v)
    return [comp for comp in nx.strongly_connected_components(G)
            if all(g[u] in comp for u in comp)]


def classify(comp):
    if any(s.q in C.FINAL_STAGES for _, s in comp):
        return "complete"
    return "critical" if all(C.money(s.q)[0] > 0 for _, s in comp) else "mixed"


def analyze_env(env):
    g = wreath_graph(env)
    sinks = sink_sccs(g)
    out = {"env": env.name, "graph_size": len(g), "sinks": []}
    critical = False
    for comp in sinks:
        kind = classify(comp)
        critical = critical or kind == "critical"
        out["sinks"].append({"kind": kind, "size": len(comp),
                             "states": sorted(comp, key=str)})
    out["critical"] = critical
    return out


def env_trace(env, limit=40):
    """События среды, фактически применённые к контракту до финала.

    Каждое событие учитывается ровно один раз; как только контракт переходит в
    финальное состояние, трассировка останавливается без лишних событий.
    """
    e, s = env.e0, C.S0
    trace = []
    for _ in range(limit):
        ev = env.lam[e]
        s2 = C.transition(ev, s)
        trace.append((ev, s.q))
        e, s = env.eta[e], s2
        if s.q in C.FINAL_STAGES:
            break
    return trace