"""Точка входа: модель, сплетение, анализ, изображения. Только локально."""
from __future__ import annotations

import json
import os

import analysis as A
import contract as C
import plots
import wreath as W

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def env_summary():
    out = {}
    for name, env in W.environments().items():
        r = W.analyze_env(env)
        out[name] = {
            "critical": r["critical"],
            "graph_size": r["graph_size"],
            "trace": [(ev, q) for ev, q in W.env_trace(env, limit=8)],
        }
    return out


def run():
    print("=" * 70)
    print("МОДЕЛЬ АВТОМАТА-ОПРЕДЕЛИТЕЛЯ A = <I, S, pi, s0, F>")
    print("=" * 70)
    print("Входной алфавит I =", C.EVENTS)
    reach = C.reachable_states()
    print("Достижимых состояний |S| =", len(reach))
    print("Финальных состояний |F| =", len(C.FINAL))
    print("Начальное состояние s0 =", C.S0)

    print()
    print("=" * 70)
    print("СПЛЕТЕНИЕ С ВНЕШНЕЙ СРЕДОЙ (критические подавтоматы)")
    print("=" * 70)
    for name, env in W.environments().items():
        r = W.analyze_env(env)
        print(f"\nСреда '{name}': размер графа сплетения = {r['graph_size']}")
        for sn in r["sinks"]:
            tag = "КРИТИЧЕСКАЯ" if sn["kind"] == "critical" else (
                "завершение" if sn["kind"] == "complete" else "смешанная")
            print(f"  стоковая компонента [{tag}], состояний = {sn['size']}")
            for e, s in sn["states"]:
                print(f"    (env={e}, state={s}, B,P,V={C.money(s.q)})")
        print("  результат:", "критично (средства застряли)" if r["critical"]
              else "гарантировано завершение")

    print()
    print("=" * 70)
    print("ВЕРОЯТНОСТНЫЙ АНАЛИЗ (базовая модель q, a)")
    print("=" * 70)
    q, a = 0.5, 0.5
    pp, pr, pb = A.outcome_probs(q, a)
    print(f"q = {q}, a = {a}")
    print(f"  P(оплата)   = {pp}")
    print(f"  P(возврат)  = {pr}")
    print(f"  P(блокировка) = {pb}")
    eb, ep, ev_ = A.money_expectation(q, a)
    print(f"  E[B] = {eb}, E[P] = {ep}, E[V] = {ev_},  сумма = {eb+ep+ev_}")
    print("  Префиксный код {1, 01, 00}:")
    for l in A.dendrogram_code(q, a):
        print(f"    {l['code']}: P = {l['prob']} -> {l['outcome']}")
    cf = A.characteristic_function(q, a)
    print("  Характеристическая функция (l2):", [round(x, 4) for x in cf],
          "норма =", round(A.l2_norm(cf), 6))

    print()
    print("=" * 70)
    print("ПРОВЕРКА МОНТЕ-КАРЛО (случайная среда)")
    print("=" * 70)
    mc = A.monte_carlo()
    print("  эмпирически :", {k: round(v, 4) for k, v in mc["empirical"].items()})
    chk = mc["model_checks"]
    print("  проверки модели:")
    print(f"    сумма P = {chk['sum_P']:.4f} (должна быть 1)")
    print(f"    P_ref эмпир = {chk['P_ref_emp']:.4f} vs предсказ = {chk['P_ref_pred']:.4f}")
    print(f"    P_bl  эмпир = {chk['P_bl_emp']:.4f} vs предсказ = {chk['P_bl_pred']:.4f}")
    print(f"    доля возврата среди не-оплат: эмпир = {chk['refund_share_emp']:.4f}, "
          f"модель = {chk['refund_share_model']:.4f} (a)")

    print()
    print("=" * 70)
    print("ИЗОБРАЖЕНИЯ")
    print("=" * 70)
    print("  ", plots.plot_contract_graph())
    print("  ", plots.plot_geometric())
    print("  ", plots.plot_dendrogram())

    summary = {
        "input_alphabet": C.EVENTS,
        "num_states": len(reach),
        "num_final": len(C.FINAL),
        "s0": str(C.S0),
        "environments": env_summary(),
        "prob": {"q": q, "a": a, "P_pay": pp, "P_ref": pr, "P_bl": pb},
        "money": {"E_B": eb, "E_P": ep, "E_V": ev_},
        "monte_carlo": mc,
    }
    results_path = os.path.join(BASE_DIR, "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nСохранено: {results_path}")


if __name__ == "__main__":
    run()