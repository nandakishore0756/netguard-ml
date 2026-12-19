import numpy as np

from netguard.evaluation.budgets import cutoff


def test_tied_budget() -> None:
    scores = np.array([0] * 980 + [0.7] * 19 + [1.0], dtype=float)
    for budget in [0.001, 0.01, 0.05]:
        threshold = cutoff(scores, budget)
        assert np.mean(scores >= threshold) <= budget
        assert np.mean(scores >= np.nextafter(threshold, -np.inf)) > budget
