"""Step 8: compare the real quantum computer with the ideal simulator.

Reads the saved job result. It submits nothing and uses no credits.
Run:  python analyze_hardware.py
"""
import json
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Statevector

from first_qaoa import TIME_A, TIME_B
from verify_formulation import all_assignments, build_qubo, energy, makespan, qaoa_circuit, qubo_to_ising

PARAMS = np.array([0.5428835225522839, 2.659139528313088])  # from first_qaoa.py, seed 7


def main():
    job = json.loads(Path("results/raw/garnet_job.json").read_text())
    counts = np.zeros(16)
    for bits, count in job["counts"].items():  # leftmost bit is q[0]
        counts[sum(int(b) << i for i, b in enumerate(bits))] = count
    assert counts.sum() == job["shots"]

    grid = all_assignments(4)
    spans = np.array([makespan(z, TIME_A, TIME_B) for z in grid])
    energies = np.array([energy(z, TIME_A, TIME_B) for z in grid])
    h, j, _ = qubo_to_ising(*build_qubo(TIME_A, TIME_B))
    scale = max(np.abs(h).max(), np.abs(j).max())
    ideal = Statevector(qaoa_circuit(h / scale, j / scale, PARAMS)).probabilities()
    real, uniform = counts / counts.sum(), np.full(16, 1 / 16)

    draws = np.random.default_rng(7).multinomial(job["shots"], real, 10000) / job["shots"]
    low, high = np.percentile(draws @ spans, [2.5, 97.5])
    kept = (uniform @ spans - real @ spans) / (uniform @ spans - ideal @ spans)
    f, e = energies.argmin(), spans.argmin()
    result = {
        "mean_makespan": {"ideal": ideal @ spans, "hardware": real @ spans,
                          "hardware_95": [low, high], "random": uniform @ spans},
        "formula_best_rate": {"ideal": ideal[f], "hardware": real[f], "random": 1 / 16},
        "true_best_rate": {"ideal": ideal[e], "hardware": real[e], "random": 1 / 16},
        "advantage_kept": kept,
        "total_variation_distance": {"hardware": 0.5 * np.abs(real - ideal).sum(),
                                     "random": 0.5 * np.abs(uniform - ideal).sum()},
    }
    Path("results/processed").mkdir(parents=True, exist_ok=True)
    Path("results/processed/hardware_comparison.json").write_text(json.dumps(result, indent=2))
    print(f"{'':28}{'simulator':>10}{'Garnet':>10}{'random':>10}")
    print(f"{'average finish time (s)':28}{ideal @ spans:10.2f}{real @ spans:10.2f}{uniform @ spans:10.2f}")
    print(f"{'  95% interval, Garnet':28}{'':10}{low:.2f} to {high:.2f}")
    print(f"{'hits formula best':28}{ideal[f]:10.1%}{real[f]:10.1%}{1/16:10.1%}")
    print(f"{'hits true best (7.5 s)':28}{ideal[e]:10.1%}{real[e]:10.1%}{1/16:10.1%}")
    print(f"\nShare of the simulator's advantage over random kept on hardware: {kept:.0%}")
    tv = result["total_variation_distance"]
    print(f"Distance from ideal (0 = identical): Garnet {tv['hardware']:.3f}, random {tv['random']:.3f}")


if __name__ == "__main__":
    main()
