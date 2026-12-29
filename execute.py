"""Step 9 (E4 and E5): run real schedules, and time every part of the scheduler.

E4: both workers run at the same time, worker A with 1 thread and worker B with
2 OpenMP threads. The observed finish time is compared with the calculated one.
E5: separate times for each step of choosing a schedule.
Needs gcc and at least 3 free CPUs. Uses no credits.
Run:  python execute.py
"""
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression

from benchmark import build, machine, run
from experiment import (LAYERS, MIN_MS, RESTARTS, THREADS_A, THREADS_B, greedy, interval, simulate,
                        spans_and_energies)
from improve_formula import evaluate
from train_model import features
from verify_formulation import all_assignments, build_qubo, qaoa_circuit, qubo_to_ising

SEED, SETS, SIZES, REPEATS, ALPHA = 11, 10, (4, 6, 8), 5, 0.02


def cpu_limit():
    path = Path("/sys/fs/cgroup/cpu.max")
    if path.exists():
        quota, period = path.read_text().split()
        if quota != "max":
            return int(quota) / int(period)
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def finish_time(lib, tasks, bits):
    """Run both workers together. Returns the sum of compute times per worker,
    in ms. Array setup is left out, as in benchmark.py."""
    load, ready = [0.0, 0.0], threading.Barrier(2)

    def worker(side, threads):
        ready.wait()
        for (task, n), bit in zip(tasks, bits):
            if bit == side:
                load[side] += run(lib, task, n, threads)[0] * 1000  # ctypes releases the GIL

    both = [threading.Thread(target=worker, args=(s, t)) for s, t in ((0, THREADS_A), (1, THREADS_B))]
    for t in both:
        t.start()
    for t in both:
        t.join()
    return load


def overhead(df, tasks, rng):
    """Time of each step for one task set, in ms."""
    out, clock = {}, time.perf_counter

    def timed(name, action):
        start = clock()
        value = action()
        out[name] = (clock() - start) * 1000
        return value

    keys = df["task"] + "_" + df["n"].astype(str)
    train = df[~keys.isin([f"{t}_{n}" for t, n in tasks])]
    model = timed("train_model", lambda: LinearRegression().fit(features(train), np.log(train["median_s"])))
    ask = pd.DataFrame([(t, n, p) for p in (THREADS_A, THREADS_B) for t, n in tasks],
                       columns=["task", "n", "threads"])
    ms = timed("predict_times", lambda: np.exp(model.predict(features(ask))) * 1000)
    a, b = ms[:len(tasks)], ms[len(tasks):]
    grid = all_assignments(len(tasks))
    timed("exact_search", lambda: spans_and_energies(grid, a, b)[0].argmin())
    timed("greedy", lambda: greedy(a, b))

    def ising():
        h, j, _ = qubo_to_ising(*build_qubo(a, b, ALPHA, 1 - ALPHA))
        scale = max(np.abs(h).max(), np.abs(j).max())
        return h / scale, j / scale

    h, j = timed("build_formula", ising)
    _, energies = evaluate(grid, a, b, ALPHA)
    spins = 1 - 2 * grid
    diagonal = spins @ h + np.einsum("ri,ij,rj->r", spins, j, spins)
    target = energies / energies.mean()
    best = timed("qaoa_parameter_search", lambda: min(
        (minimize(lambda x: simulate(diagonal, x) @ target, rng.uniform(0, 1, 2 * LAYERS),
                  method="COBYLA", options={"maxiter": 200}) for _ in range(RESTARTS)), key=lambda r: r.fun))
    circuit = timed("build_circuit", lambda: qaoa_circuit(h, j, best.x))
    timed("transpile", lambda: transpile(circuit, basis_gates=["rz", "sx", "x", "cx"],
                                         optimization_level=1, seed_transpiler=SEED))
    timed("simulate_circuit", lambda: Statevector(circuit).probabilities())
    return out


def main():
    need, have = THREADS_A + THREADS_B, cpu_limit()
    if have < need:
        sys.exit(f"This machine allows {have:.1f} CPUs. At least {need} are needed.")
    source = sorted(Path("results/processed").glob("predictions_2*.csv"))[-1]
    df = pd.read_csv(source)
    lib, rng = build(), np.random.default_rng(SEED)
    old = df.pivot(index=["task", "n"], columns="threads", values="median_s") * 1000
    pool = old.index[old[THREADS_A] >= MIN_MS]

    # Fresh single-task times, so that a change of machine is not counted as an error.
    now = {}
    for t in (THREADS_A, THREADS_B):
        for task, n in pool:
            run(lib, task, n, t)  # warm-up
            now[task, n, t] = float(np.median([run(lib, task, n, t)[0] for _ in range(REPEATS)])) * 1000
    print("  measured single tasks", flush=True)

    sets = [(n, [pool[i] for i in rng.choice(len(pool), n, replace=False)]) for n in SIZES for _ in range(SETS)]
    schedules = []
    for number, (n, tasks) in enumerate(sets):
        a, b = (np.array([now[task, size, t] for task, size in tasks]) for t in (THREADS_A, THREADS_B))
        grid = all_assignments(n)
        spans, first = evaluate(grid, a, b, 0.5)
        _, tuned = evaluate(grid, a, b, ALPHA)
        for method, row in (("exact", spans.argmin()), ("formula_old", first.argmin()),
                            ("formula_tuned", tuned.argmin()), ("greedy", greedy(a, b))):
            schedules.append({"set": number, "tasks": n, "method": method, "row": int(row),
                              "names": "; ".join(f"{t}-{s}" for t, s in tasks),
                              "calculated_ms": float(spans[row]), "list": tasks, "bits": grid[row]})
    seen = {i: [] for i in range(len(schedules))}
    order = [i for i in seen for _ in range(REPEATS)]
    rng.shuffle(order)  # so that a busy period does not hit one method only
    for done, i in enumerate(order, 1):
        seen[i].append(max(finish_time(lib, schedules[i]["list"], schedules[i]["bits"])))
        if done % 100 == 0:
            print(f"  {done}/{len(order)} schedule runs", flush=True)
    for i, s in enumerate(schedules):
        s["observed_ms"] = float(np.median(seen[i]))
        s["difference_pct"] = 100 * (s["observed_ms"] / s["calculated_ms"] - 1)
        del s["list"], s["bits"]
    e4 = pd.DataFrame(schedules)

    warm = np.random.default_rng(0)
    overhead(df, sets[0][1], warm)  # first call loads libraries
    e5 = pd.DataFrame([{"tasks": n, **overhead(df, tasks, rng)} for n, tasks in sets])

    boot, summary = np.random.default_rng(1), {}
    print("\nE4: observed against calculated finish time")
    print(f"{'tasks':>5}{'difference':>24}{'rank kept: exact beats old formula':>38}")
    for n in SIZES:
        part = e4[e4["tasks"] == n]
        per_set = part.groupby("set")["difference_pct"].mean()
        mean, low, high = interval(per_set, boot)
        wide = part.pivot(index="set", columns="method", values="observed_ms")
        differ = part.pivot(index="set", columns="method", values="row")
        test = differ["exact"] != differ["formula_old"]
        wins = int((wide["exact"] < wide["formula_old"])[test].sum())
        extra = {m: interval(100 * (wide[m] / wide["exact"] - 1), boot)
                 for m in ("formula_old", "formula_tuned", "greedy")}
        summary[str(n)] = {"difference_pct": [mean, low, high], "exact_beats_old_formula": [wins, int(test.sum())],
                           "observed_extra_pct": {k: list(v) for k, v in extra.items()}}
        print(f"{n:5d}{f'{mean:+.1f}% [{low:+.1f}, {high:+.1f}]':>24}{f'{wins} of {int(test.sum())}':>38}")
    print("\nObserved extra finish time over the exact schedule (mean, 95% interval)")
    for n in SIZES:
        cells = "   ".join(f"{m} {v[0]:.1f}% [{v[1]:.1f}, {v[2]:.1f}]"
                           for m, v in summary[str(n)]["observed_extra_pct"].items())
        print(f"{n:5d}   {cells}")
    steps = e5.groupby("tasks").median()
    print("\nE5: median time of each step, ms")
    print(steps.T.round(3).to_string())

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("results/processed")
    e4.to_csv(out / f"executed_schedules_{stamp}.csv", index=False)
    e5.to_csv(out / f"overhead_{stamp}.csv", index=False)
    (out / f"execution_{stamp}.json").write_text(json.dumps(
        {"data_type": "measured on this machine", "source": source.name, "seed": SEED, "sets_per_size": SETS,
         "repeats": REPEATS, "alpha_tuned": ALPHA, "threads": [THREADS_A, THREADS_B], "cpu_limit": have,
         "machine": machine(), "e4": summary, "e5_median_ms": {str(k): v for k, v in steps.T.to_dict().items()}},
        indent=2))
    print(f"\nSaved to {out}/execution_{stamp}.json and two .csv files")


if __name__ == "__main__":
    main()
