"""Step 2: schedule 4 tasks on 2 workers with a real QAOA circuit (simulator only).

Task times are SYNTHETIC example values, not measurements. No credits are used.
Run:  python first_qaoa.py
"""
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import qiskit
import scipy
from qiskit import qasm2, transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from verify_formulation import (all_assignments, build_qubo, energy, makespan,
                                qaoa_circuit, qubo_to_ising)

SEED, LAYERS, SHOTS, RESTARTS = 7, 1, 1024, 5
TASKS = ["matrix", "sort", "integrate", "memory"]
TIME_A = np.array([8.0, 6.0, 5.0, 3.0])  # seconds on worker A
TIME_B = np.array([3.0, 4.0, 2.0, 2.5])  # seconds on worker B


def describe(z):
    a = [t for t, bit in zip(TASKS, z) if bit == 0]
    b = [t for t, bit in zip(TASKS, z) if bit == 1]
    return f"A={a} B={b}"


def main():
    rng = np.random.default_rng(SEED)
    grid = all_assignments(len(TASKS))
    spans = np.array([makespan(z, TIME_A, TIME_B) for z in grid])
    energies = np.array([energy(z, TIME_A, TIME_B) for z in grid])

    h, j, _ = qubo_to_ising(*build_qubo(TIME_A, TIME_B))
    scale = max(np.abs(h).max(), np.abs(j).max())
    h, j = h / scale, j / scale

    def probs(params):
        return Statevector(qaoa_circuit(h, j, params)).probabilities()

    start = time.perf_counter()
    runs = [minimize(lambda x: probs(x) @ energies, rng.uniform(0, 1, 2 * LAYERS),
                     method="COBYLA", options={"maxiter": 200}) for _ in range(RESTARTS)]
    tuning_seconds = time.perf_counter() - start
    params = min(runs, key=lambda r: r.fun).x

    circuit = qaoa_circuit(h, j, params)
    p = probs(params)
    qaoa_counts = rng.multinomial(SHOTS, p / p.sum())
    random_counts = rng.multinomial(SHOTS, np.full(len(grid), 1 / len(grid)))
    native = transpile(circuit, basis_gates=["rz", "sx", "x", "cx"],
                       optimization_level=1, seed_transpiler=SEED)

    exact, formula = spans.argmin(), energies.argmin()
    result = {
        "data_type": "synthetic task times, ideal noise-free simulator",
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED, "layers": LAYERS, "shots": SHOTS, "restarts": RESTARTS,
        "time_a": TIME_A.tolist(), "time_b": TIME_B.tolist(),
        "params": params.tolist(), "tuning_seconds": tuning_seconds,
        "qubits": circuit.num_qubits, "depth": native.depth(),
        "two_qubit_gates": native.count_ops().get("cx", 0),
        "best_makespan": spans[exact], "formula_makespan": spans[formula],
        "qaoa_mean_makespan": qaoa_counts @ spans / SHOTS,
        "random_mean_makespan": random_counts @ spans / SHOTS,
        "qaoa_formula_optimum_rate": qaoa_counts[formula] / SHOTS,
        "random_formula_optimum_rate": random_counts[formula] / SHOTS,
        "qaoa_counts": qaoa_counts.tolist(), "random_counts": random_counts.tolist(),
        "versions": {"python": platform.python_version(), "qiskit": qiskit.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
    }
    out = Path("results/raw")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    (out / f"first_qaoa_{stamp}.json").write_text(json.dumps(result, indent=2))
    # Only basic gates, so that other tools can read the file.
    measured = transpile(circuit, basis_gates=["h", "rx", "rz", "cx"],
                         optimization_level=0, seed_transpiler=SEED)
    measured.measure_all()
    (out / f"first_qaoa_{stamp}.qasm").write_text(qasm2.dumps(measured))

    print(circuit.draw("text", fold=110))
    print(f"\nBest schedule    : {describe(grid[exact])} -> {spans[exact]:.1f} s")
    print(f"Formula's choice : {describe(grid[formula])} -> {spans[formula]:.1f} s")
    print(f"\n{'':18}{'QAOA':>8}{'random':>8}")
    print(f"{'average makespan':18}{result['qaoa_mean_makespan']:8.2f}{result['random_mean_makespan']:8.2f}")
    print(f"{'hits formula best':18}{result['qaoa_formula_optimum_rate']:8.1%}{result['random_formula_optimum_rate']:8.1%}")
    print("\nMost frequent QAOA answers:")
    for r in np.argsort(-qaoa_counts, kind="stable")[:3]:
        print(f"  {qaoa_counts[r]:4d} shots  {describe(grid[r])} -> {spans[r]:.1f} s")
    print(f"\nqubits={circuit.num_qubits} depth={native.depth()} two-qubit gates={result['two_qubit_gates']}")
    print(f"Saved to {out}/first_qaoa_{stamp}.json and .qasm")


if __name__ == "__main__":
    main()
