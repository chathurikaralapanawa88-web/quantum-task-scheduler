"""Run:  pytest"""
import numpy as np

from experiment import best_of, greedy, qaoa, simulate, spans_and_energies
from verify_formulation import all_assignments, build_qubo, energy, makespan, qubo_to_ising

A, B = np.array([8.0, 6.0, 5.0, 3.0]), np.array([3.0, 4.0, 2.0, 2.5])
GRID = all_assignments(4)


def test_formula_qubo_and_ising_agree_for_any_weights():
    for alpha in (0.02, 0.5):
        q, c = build_qubo(A, B, alpha, 1 - alpha)
        h, j, offset = qubo_to_ising(q, c)
        for z in GRID:
            s, e = 1 - 2 * z, energy(z, A, B, alpha, 1 - alpha)
            assert np.isclose(z @ q @ z + c, e) and np.isclose(s @ h + s @ j @ s + offset, e)


def test_exact_search_finds_known_best_schedule():
    spans, _ = spans_and_energies(GRID, A, B)
    assert spans.min() == 7.5
    assert list(GRID[spans.argmin()]) == [1, 0, 1, 1]


def test_greedy_returns_a_valid_schedule():
    assert makespan(GRID[greedy(A, B)], A, B) >= 7.5


def test_qaoa_beats_random_and_is_reproducible():
    spans, energies = spans_and_energies(GRID, A, B)
    p1 = qaoa(GRID, A, B, energies, np.random.default_rng(1))
    p2 = qaoa(GRID, A, B, energies, np.random.default_rng(1))
    assert np.allclose(p1, p2) and np.isclose(p1.sum(), 1)
    assert p1 @ energies < energies.mean()


def test_simulator_keeps_probability():
    assert np.isclose(simulate(np.arange(16.0), [0.3, 0.7]).sum(), 1)


def test_best_of_many_shots_reaches_formula_best():
    spans, energies = spans_and_energies(GRID, A, B)
    uniform = np.full(16, 1 / 16)
    assert np.isclose(best_of(uniform, energies, spans, 1), spans.mean())
    assert np.isclose(best_of(uniform, energies, spans, 5000), spans[energies.argmin()])
