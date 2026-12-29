"""Checks the scheduling formulation used in PROJECT_SPEC.md.

All task times here are SYNTHETIC random numbers, not hardware measurements.
Run:  pip install numpy scipy qiskit  &&  python verify_formulation.py
"""
import itertools

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

SEED = 7
LAYERS = 2
RESTARTS = 3
INSTANCES = 20


def loads(z, a, b):
    """z[i] = 0 -> task i on worker A, 1 -> worker B."""
    return np.sum(a * (1 - z)), np.sum(b * z)


def makespan(z, a, b):
    return max(loads(z, a, b))


def energy(z, a, b, alpha=0.5, gamma=0.5):
    load_a, load_b = loads(z, a, b)
    return alpha * (load_a + load_b) ** 2 + gamma * (load_a - load_b) ** 2


def build_qubo(a, b, alpha=0.5, gamma=0.5):
    """Return Q (upper triangular) and constant so energy = z'Qz + constant."""
    total = a.sum()
    s, d = b - a, -(a + b)  # load sum = total + s.z, load difference = total + d.z
    full = alpha * np.outer(s, s) + gamma * np.outer(d, d)
    q = np.triu(2 * full, 1)
    q += np.diag(np.diag(full) + 2 * total * (alpha * s + gamma * d))
    return q, (alpha + gamma) * total**2


def qubo_to_ising(q, constant):
    """Substitute z = (1 - Z) / 2. Return fields h, couplings J, offset."""
    n = len(q)
    h, j, offset = np.zeros(n), np.zeros((n, n)), constant
    for i in range(n):
        h[i] -= q[i, i] / 2
        offset += q[i, i] / 2
        for k in range(i + 1, n):
            j[i, k] = q[i, k] / 4
            h[i] -= q[i, k] / 4
            h[k] -= q[i, k] / 4
            offset += q[i, k] / 4
    return h, j, offset


def qaoa_circuit(h, j, params):
    n, p = len(h), len(params) // 2
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for g, m in zip(params[:p], params[p:]):
        for i in range(n):
            qc.rz(2 * g * h[i], i)
            for k in range(i + 1, n):
                qc.rzz(2 * g * j[i, k], i, k)
        qc.rx(2 * m, range(n))
    return qc


def all_assignments(n):
    """Row r holds the bits of r with qubit 0 first (Qiskit little-endian)."""
    return np.array([[(r >> i) & 1 for i in range(n)] for r in range(2**n)])


def run_qaoa(h, j, energies, rng):
    scale = max(np.abs(h).max(), np.abs(j).max())
    h, j = h / scale, j / scale

    def probs(params):
        return Statevector(qaoa_circuit(h, j, params)).probabilities()

    best = min(
        (minimize(lambda x: probs(x) @ energies, rng.uniform(0, 1, 2 * LAYERS),
                  method="COBYLA", options={"maxiter": 150})
         for _ in range(RESTARTS)),
        key=lambda r: r.fun,
    )
    return probs(best.x)


def main():
    rng = np.random.default_rng(SEED)
    for n in (4, 6, 8):
        grid = all_assignments(n)
        gaps, p_qaoa, p_uniform, mean_q, mean_u = [], [], [], [], []
        for _ in range(INSTANCES):
            a = rng.uniform(1, 10, n)
            b = a / rng.uniform(1, 3, n)  # worker B is 1x to 3x faster
            q, constant = build_qubo(a, b)
            h, j, offset = qubo_to_ising(q, constant)
            direct = np.array([energy(z, a, b) for z in grid])
            via_qubo = np.array([z @ q @ z + constant for z in grid])
            spins = 1 - 2 * grid
            via_ising = np.array([s @ h + s @ j @ s + offset for s in spins])
            assert np.allclose(direct, via_qubo) and np.allclose(direct, via_ising)

            spans = np.array([makespan(z, a, b) for z in grid])
            ratio = spans[direct.argmin()] / spans.min()
            assert ratio <= np.sqrt(2) + 1e-9
            gaps.append(ratio - 1)

            probs = run_qaoa(h, j, direct, rng)
            optimal = np.isclose(direct, direct.min())
            p_qaoa.append(probs[optimal].sum())
            p_uniform.append(optimal.mean())
            mean_q.append(probs @ spans / spans.min())
            mean_u.append(spans.mean() / spans.min())
        shots = 1024
        random_hit = 1 - (1 - np.mean(p_uniform)) ** shots
        print(f"tasks={n} qubits={n} | formula/QUBO/Ising agree: yes | "
              f"proxy gap mean {np.mean(gaps):.1%} max {np.max(gaps):.1%}")
        print(f"    P(optimum) per shot: QAOA {np.mean(p_qaoa):.3f}, random {np.mean(p_uniform):.3f}")
        print(f"    average makespan / best: QAOA {np.mean(mean_q):.2f}, random {np.mean(mean_u):.2f}")
        print(f"    random guessing finds the optimum in {shots} shots: {random_hit:.1%}")


if __name__ == "__main__":
    main()
