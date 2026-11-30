"""Изображения: граф, геометрический образ, дендрограмма (в out/)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import contract as C
import wreath as W

INPUT_BASE = len(C.EVENTS) + 1   # база кодирования входов = 9
OUTPUT_BASE = 3                  # база кодирования выходов


def _out_dir():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(d, exist_ok=True)
    return d


def plot_contract_graph(path=None):
    path = path or _out_dir()
    g = C.build_graph()
    G = nx.DiGraph()
    for s, edges in g.items():
        G.add_node(s)
        for e, ns in edges.items():
            if ns != s:
                G.add_edge(s, ns, label=e)
    layers = {}
    for s in G.nodes():
        layers.setdefault(s.q, []).append(s)
    pos = {}
    for qi, q in enumerate(layers):
        for i, s in enumerate(sorted(layers[q], key=str)):
            pos[s] = (i - (len(layers[q]) - 1) / 2, -qi)
    color_map = {C.IDLE: "skyblue", C.DEPOSITED: "khaki",
                 C.PENDING: "orange", C.APPROVED: "limegreen",
                 C.REFUNDED: "lightcoral"}
    nc = [color_map[s.q] for s in G.nodes()]
    fig, ax = plt.subplots(figsize=(12, 7))
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowstyle="-|>",
                           connectionstyle="arc3,rad=0.15", edge_color="gray")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=nc, node_size=1200,
                           edgecolors="black")
    labels = {s: f"{s.q}\nd={s.d}\n{','.join(sorted(s.k)) or '0'}"
              for s in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=7)
    edge_lab = {(u, v): e for u, d in g.items() for e, v in d.items() if v != u}
    nx.draw_networkx_edge_labels(G, pos, {k: v for k, v in edge_lab.items()
                                          if k in G.edges()},
                                 ax=ax, font_size=5, label_pos=0.6)
    ax.set_title("Граф достижимых состояний автомата-определителя")
    ax.axis("off")
    f = os.path.join(path, "contract_graph.png")
    fig.tight_layout()
    fig.savefig(f, dpi=140)
    plt.close(fig)
    return f


def _event_code(event):
    return C.EVENTS.index(event) + 1


def _out_code(s):
    return 2 if s.q in C.FINAL_STAGES else 1


def _stage_class(q):
    if q == C.APPROVED:
        return "оплата"
    if q == C.REFUNDED:
        return "возврат"
    return "не разрешено"


def path_geometric(events):
    points = [(0.0, 0.0)]
    s = C.S0
    X = Y = 0.0
    for a in events:
        s2 = C.transition(a, s)
        X += _event_code(a) * INPUT_BASE ** (-len(points))
        Y += _out_code(s2) * OUTPUT_BASE ** (-len(points))
        points.append((X, Y))
        s = s2
    return points


def sample_geometric_image(n_words=4000, depth=14, seed=0):
    rng = np.random.default_rng(seed)
    clouds = {"оплата": ([], []), "возврат": ([], []), "не разрешено": ([], [])}
    for _ in range(n_words):
        s = C.S0
        X = Y = 0.0
        for i in range(1, depth + 1):
            ev = C.EVENTS[rng.integers(0, len(C.EVENTS))]
            s2 = C.transition(ev, s)
            X += _event_code(ev) * INPUT_BASE ** (-i)
            Y += _out_code(s2) * OUTPUT_BASE ** (-i)
            clouds[_stage_class(s2.q)][0].append(X)
            clouds[_stage_class(s2.q)][1].append(Y)
            s = s2
    return clouds


def plot_geometric(path=None):
    path = path or _out_dir()
    fig, ax = plt.subplots(figsize=(9, 8))
    clouds = sample_geometric_image(n_words=6000, depth=16)
    xs = np.concatenate([clouds[k][0] for k in clouds])
    ys = np.concatenate([clouds[k][1] for k in clouds])
    hb = ax.hexbin(xs, ys, gridsize=90, cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax, pad=0.02).set_label("плотность точек образа")
    ax.axhline(0.5, color="red", ls="--", lw=1.5,
               label="Y = 1/2 (граница критичности)")
    traces = {
        "success": (W.environments()["success"], "white"),
        "timeout-refund": (W.environments()["timeout-refund"], "cyan"),
        "no-founder-acts": (W.environments()["no-founder-acts"], "lime"),
        "one-vote-stuck": (W.environments()["one-vote-stuck"], "orange"),
    }
    for name, (env, color) in traces.items():
        evs = [ev for ev, _ in W.env_trace(env, limit=12)][:10]
        pts = path_geometric(evs)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=color,
                label=name, lw=2.2, ms=5, markeredgecolor="black")
    ax.set_xlim(0, 1)
    ax.set_ylim(1 / 3 - 0.02, 0.56)
    ax.set_xlabel("X — код входной последовательности (база 9)")
    ax.set_ylabel("Y — код выходной последовательности (база 3)")
    ax.set_title("Геометрический образ автомата (плотность) и пути сред")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", fontsize=8)
    f = os.path.join(path, "geometric_image.png")
    fig.tight_layout()
    fig.savefig(f, dpi=140)
    plt.close(fig)
    return f


def plot_dendrogram(path=None):
    path = path or _out_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [("1", "оплата", 0.5, "limegreen"),
              ("01", "возврат", 0.25, "purple"),
              ("00", "блокировка", 0.25, "red")]
    for (code, _, prob, col), x in zip(labels, (0.5, 0.25, 0.75)):
        ax.bar(x, prob, width=0.4, bottom=0, color=col, edgecolor="black",
               align="center")
        ax.text(x, prob + 0.01, f"{code} ({prob:.2f})", ha="center", fontsize=9)
    for x1, x2 in [(0.5, 0.25), (0.5, 0.75), (0.25, 0.125), (0.25, 0.375)]:
        ax.plot([x1, x2], [0, 0], color="black", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("вероятность 2^{-len}")
    ax.set_title("Дендрограмма исходов (p=2, префиксный код {1, 01, 00})")
    f = os.path.join(path, "dendrogram.png")
    fig.tight_layout()
    fig.savefig(f, dpi=140)
    plt.close(fig)
    return f