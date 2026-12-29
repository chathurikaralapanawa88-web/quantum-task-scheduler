"""Step 6, MAIN EXPERIMENT: which adds the most delay, the AI prediction,
the quadratic formula, or QAOA?

Task times are the MEASURED values from benchmark.py. Schedules are evaluated
by calculation from those times. QAOA runs on an ideal noise-free simulator.
Uses no credits. Run:  python experiment.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from verify_formulation import all_assignments, build_qubo, qaoa_circuit, qubo_to_ising

# Fixed before the run, not tuned on these results.
SEED, SETS, SIZES, LAYERS, RESTARTS, BEST_OF = 7, 30, (4, 6, 8), 2, 3, 10
MIN_MS, THREADS_A, THREADS_B = 20, 1, 2
MODELS = ("Linear Regression", "Random Forest")


def spans_and_energies(grid, a, b):
    load_a, load_b = (1 - grid) @ a, grid @ b
    return np.maximum(load_a, load_b), load_a**2 + load_b**2


def greedy(a, b):
    """Longest task first, each to the worker that would finish it sooner."""
    load, row = [0.0, 0.0], 0
    for i in np.argsort(-a):
        if load[0] + a[i] <= load[1] + b[i]:
            load[0] += a[i]
        else:
            load[1] += b[i]
            row |= 1 << int(i)
    return row


def simulate(diagonal, params):
    """The QAOA circuit as matrix operations: fast enough for parameter tuning."""
    n = int(np.log2(len(diagonal)))
    state = np.full(len(diagonal), len(diagonal) ** -0.5, dtype=complex)
    p = len(params) // 2
    for g, m in zip(params[:p], params[p:]):
        state = state * np.exp(-1j * g * diagonal)
        for q in range(n):
            s = state.reshape(-1, 2, 2**q)
            state = np.stack([np.cos(m) * s[:, 0] - 1j * np.sin(m) * s[:, 1],
                              np.cos(m) * s[:, 1] - 1j * np.sin(m) * s[:, 0]], axis=1).ravel()
    return np.abs(state) ** 2


def qaoa(grid, a, b, energies, rng, alpha=0.5, gamma=0.5):
    h, j, _ = qubo_to_ising(*build_qubo(a, b, alpha, gamma))
    scale = max(np.abs(h).max(), np.abs(j).max())
    h, j = h / scale, j / scale
    spins = 1 - 2 * grid
    diagonal = spins @ h + np.einsum("ri,ij,rj->r", spins, j, spins)
    target = energies / energies.mean()
    best = min((minimize(lambda x: simulate(diagonal, x) @ target, rng.uniform(0, 1, 2 * LAYERS),
                         method="COBYLA", options={"maxiter": 200}) for _ in range(RESTARTS)),
               key=lambda r: r.fun)
    # The reported result comes from the real circuit, and must match the fast version.
    probs = Statevector(qaoa_circuit(h, j, best.x)).probabilities()
    assert np.allclose(probs, simulate(diagonal, best.x), atol=1e-9)
    return probs


def best_of(probs, energies, spans, k):
    """Average makespan if k shots are taken and the lowest-energy one is used."""
    order = np.argsort(energies, kind="stable")
    tail = np.clip(1 - np.concatenate([[0], np.cumsum(probs[order])]), 0, 1) ** k
    return float((tail[:-1] - tail[1:]) @ spans[order])


def interval(values, rng):
    v = np.asarray(values)
    means = v[rng.integers(0, len(v), (5000, len(v)))].mean(axis=1)
    return v.mean(), *np.percentile(means, [2.5, 97.5])


def main():
    files = sorted(Path("results/processed").glob("predictions_2*.csv"))
    if not files:
        sys.exit("No predictions found. Run train_model.py first.")
    df = pd.read_csv(files[-1])
    times = {}
    for name, col in (("measured", "median_s"), *((m, m) for m in MODELS)):
        times[name] = df.pivot(index=["task", "n"], columns="threads", values=col) * 1000
    pool = times["measured"].index[times["measured"][THREADS_A] >= MIN_MS]
    rng, boot, records = np.random.default_rng(SEED), np.random.default_rng(SEED + 1), []
    clock = {"exact": 0.0, "qaoa": 0.0}

    for n in SIZES:
        grid = all_assignments(n)
        uniform = np.full(2**n, 2.0**-n)
        for number in range(SETS):
            chosen = pool[rng.choice(len(pool), n, replace=False)]
            real_a, real_b = (times["measured"].loc[chosen, t].to_numpy()
                              for t in (THREADS_A, THREADS_B))
            real, _ = spans_and_energies(grid, real_a, real_b)
            row = {"tasks": n, "set": number, "best_ms": real.min(),
                   "names": "; ".join(f"{t}-{s}" for t, s in chosen)}
            for source in times:
                a, b = (times[source].loc[chosen, t].to_numpy() for t in (THREADS_A, THREADS_B))
                start = time.perf_counter()
                spans, energies = spans_and_energies(grid, a, b)
                exact = spans.argmin()
                clock["exact"] += time.perf_counter() - start
                start = time.perf_counter()
                probs = qaoa(grid, a, b, energies, rng)
                clock["qaoa"] += time.perf_counter() - start
                for method, value in {
                    "exact": real[exact], "formula": real[energies.argmin()],
                    "greedy": real[greedy(a, b)], "random": uniform @ real, "qaoa": probs @ real,
                    "random_best": best_of(uniform, energies, real, BEST_OF),
                    "qaoa_best": best_of(probs, energies, real, BEST_OF),
                }.items():
                    row[f"{source}|{method}"] = 100 * (value / real.min() - 1)
            records.append(row)
        print(f"  finished {SETS} task sets with {n} tasks", flush=True)

    r = pd.DataFrame(records)
    ai = MODELS[0]
    r["prediction_error"] = r[f"{ai}|exact"] - r["measured|exact"]
    r["formula_error"] = r["measured|formula"] - r["measured|exact"]
    r["qaoa_error"] = r["measured|qaoa"] - r["measured|formula"]
    r["total"] = r[f"{ai}|qaoa"] - r["measured|exact"]
    out, stamp = Path("results/processed"), files[-1].stem.replace("predictions_", "")
    r.to_csv(out / f"experiment_{stamp}.csv", index=False)

    summary = {}
    print(f"\nEXTRA FINISH TIME compared with the best schedule (mean, 95% interval, AI = {ai})")
    print(f"{'tasks':>5}{'AI prediction':>22}{'formula':>22}{'QAOA':>22}{'all together':>24}")
    for n in SIZES:
        part, cells = r[r["tasks"] == n], ""
        for col, width in (("prediction_error", 22), ("formula_error", 22), ("qaoa_error", 22), ("total", 24)):
            mean, low, high = interval(part[col], boot)
            summary[f"{n}|{col}"] = [mean, low, high]
            cells += f"{f'{mean:.1f}% [{low:.1f}, {high:.1f}]':>{width}}"
        print(f"{n:5d}{cells}")

    methods = ["exact", "formula", "greedy", "qaoa", "random", "qaoa_best", "random_best"]
    print("\nALL METHODS, mean extra finish time")
    print(f"{'tasks':>5} {'times given':18}{'exact':>8}{'formula':>9}{'greedy':>8}{'QAOA':>8}{'random':>8}"
          f"{f'QAOA*':>8}{f'random*':>9}")
    for n in SIZES:
        for source in times:
            m = r[r["tasks"] == n][[f"{source}|{k}" for k in methods]].mean()
            summary[f"{n}|{source}"] = dict(zip(methods, m))
            print(f"{n:5d} {source:18}" + "".join(f"{v:{w}.1f}%" for v, w in zip(m, (7, 8, 7, 7, 7, 7, 8))))
    print(f"* best of {BEST_OF} shots, chosen by the formula")
    runs = len(r) * len(times)
    print(f"\nTime to choose one schedule: exact search {clock['exact']/runs*1000:.3f} ms, "
          f"simulated QAOA {clock['qaoa']/runs*1000:.0f} ms")
    (out / f"experiment_{stamp}.json").write_text(json.dumps(
        {"data_type": "measured task times, calculated schedules, ideal simulator",
         "source": files[-1].name, "seed": SEED, "sets_per_size": SETS, "layers": LAYERS,
         "restarts": RESTARTS, "best_of": BEST_OF, "min_task_ms": MIN_MS, "pool_size": len(pool),
         "threads": [THREADS_A, THREADS_B], "ms_per_schedule": {k: v / runs * 1000 for k, v in clock.items()},
         "summary": summary}, indent=2))
    print(f"Saved to {out}/experiment_{stamp}.csv and .json")


if __name__ == "__main__":
    main()
