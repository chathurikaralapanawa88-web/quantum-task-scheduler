"""Step 7: can better weights reduce the formula error found by experiment.py?

E = alpha * (L_A + L_B)^2 + gamma * (L_A - L_B)^2, with gamma = 1 - alpha.
alpha is chosen on tuning tasks. The comparison uses other tasks, which were
not used for tuning. Measured times, ideal simulator, no credits.
Run:  python improve_formula.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import (BEST_OF, MIN_MS, MODELS, THREADS_A, THREADS_B, best_of, interval, qaoa)
from verify_formulation import all_assignments

TUNE_SEED, TEST_SEED, TUNE_SETS, TEST_SETS, SIZES = 101, 202, 200, 30, (4, 6, 8)
ALPHAS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
OLD, AI = 0.5, MODELS[0]


def evaluate(grid, a, b, alpha):
    load_a, load_b = (1 - grid) @ a, grid @ b
    return (np.maximum(load_a, load_b),
            alpha * (load_a + load_b) ** 2 + (1 - alpha) * (load_a - load_b) ** 2)


def main():
    source = sorted(Path("results/processed").glob("predictions_2*.csv"))[-1]
    df = pd.read_csv(source)
    times = {k: df.pivot(index=["task", "n"], columns="threads", values=c) * 1000
             for k, c in (("measured", "median_s"), (AI, AI))}
    pool = times["measured"].index[times["measured"][THREADS_A] >= MIN_MS]
    tune, test = pool[::2], pool[1::2]  # alternate sizes, no overlap
    pick = lambda src, chosen: [times[src].loc[chosen, t].to_numpy() for t in (THREADS_A, THREADS_B)]

    rng, loss = np.random.default_rng(TUNE_SEED), {alpha: [] for alpha in ALPHAS}
    for n in SIZES:
        grid = all_assignments(n)
        for _ in range(TUNE_SETS):
            a, b = pick("measured", tune[rng.choice(len(tune), n, replace=False)])
            for alpha in ALPHAS:
                spans, energies = evaluate(grid, a, b, alpha)
                loss[alpha].append(spans[energies.argmin()] / spans.min() - 1)
    curve = {alpha: 100 * float(np.mean(v)) for alpha, v in loss.items()}
    new = min(curve, key=curve.get)
    print("TUNING tasks, formula error for each alpha:")
    print("  " + "  ".join(f"{k}: {v:.1f}%" for k, v in curve.items()))
    print(f"Chosen alpha = {new} (before: {OLD})\n")

    rng, boot, rows = np.random.default_rng(TEST_SEED), np.random.default_rng(1), []
    for n in SIZES:
        grid = all_assignments(n)
        uniform = np.full(2**n, 2.0**-n)
        for _ in range(TEST_SETS):
            chosen = test[rng.choice(len(test), n, replace=False)]
            real, _ = evaluate(grid, *pick("measured", chosen), OLD)
            row = {"tasks": n}
            for src in times:
                a, b = pick(src, chosen)
                for label, alpha in (("old", OLD), ("new", new)):
                    _, energies = evaluate(grid, a, b, alpha)
                    probs = qaoa(grid, a, b, energies, rng, alpha, 1 - alpha)
                    for method, value in {
                        "formula": real[energies.argmin()], "qaoa": probs @ real,
                        "random": uniform @ real,
                        "qaoa_best": best_of(probs, energies, real, BEST_OF),
                        "random_best": best_of(uniform, energies, real, BEST_OF)}.items():
                        row[f"{src}|{label}|{method}"] = 100 * (value / real.min() - 1)
            rows.append(row)
    r = pd.DataFrame(rows)

    summary = {}
    print("TEST tasks (not used for tuning), mean extra finish time with 95% interval")
    methods = ["formula", "qaoa", "random", "qaoa_best", "random_best"]
    print(f"{'tasks':>5} {'times given':18}{'weights':8}" + "".join(
        f"{h:>21}" for h in ("formula, exact", "QAOA", "random", f"QAOA*", "random*")))
    for n in SIZES:
        for src in times:
            for label in ("old", "new"):
                cells = ""
                for m in methods:
                    mean, low, high = interval(r[r["tasks"] == n][f"{src}|{label}|{m}"], boot)
                    summary[f"{n}|{src}|{label}|{m}"] = [mean, low, high]
                    cells += f"{f'{mean:.1f}% [{low:.1f}, {high:.1f}]':>21}"
                print(f"{n:5d} {src:18}{label:8}{cells}")
    print(f"* best of {BEST_OF} shots, chosen by the formula")
    out, stamp = Path("results/processed"), source.stem.replace("predictions_", "")
    r.to_csv(out / f"improved_formula_{stamp}.csv", index=False)
    (out / f"improved_formula_{stamp}.json").write_text(json.dumps(
        {"source": source.name, "tuning_curve": curve, "old_alpha": OLD, "new_alpha": new,
         "tuning_tasks": len(tune), "test_tasks": len(test), "tune_sets": TUNE_SETS,
         "test_sets": TEST_SETS, "summary": summary}, indent=2))
    print(f"Saved to {out}/improved_formula_{stamp}.csv and .json")


if __name__ == "__main__":
    main()
