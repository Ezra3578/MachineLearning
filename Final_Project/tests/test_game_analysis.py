"""Equilibria, exploitability and the empirical game, on games with known solutions."""

import numpy as np
import pytest

from Final_Project.src import game_analysis
from Final_Project.src.game_analysis import regrets, support_enumeration

from .conftest import REPO_ROOT

RUNS = REPO_ROOT / "Final_Project/results/runs"


def test_matching_pennies_has_one_mixed_equilibrium():
    a = np.array([[1.0, -1.0], [-1.0, 1.0]])
    equilibria = support_enumeration(a, -a)
    assert len(equilibria) == 1
    x, y = equilibria[0]
    assert np.allclose(x, [0.5, 0.5]) and np.allclose(y, [0.5, 0.5])
    assert regrets(a, -a, x, y) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_prisoners_dilemma_has_the_defect_defect_equilibrium_and_cooperation_is_exploitable():
    a = np.array([[3.0, 0.0], [5.0, 1.0]])  # rows: cooperate, defect
    equilibria = support_enumeration(a, a.T)
    assert len(equilibria) == 1
    x, y = equilibria[0]
    assert np.allclose(x, [0, 1]) and np.allclose(y, [0, 1])
    cooperate = np.array([1.0, 0.0])
    # Each player gains 2 by defecting against cooperation.
    assert regrets(a, a.T, cooperate, cooperate) == pytest.approx((2.0, 2.0))


def test_coordination_game_has_two_pure_and_one_mixed_equilibrium():
    a = np.array([[2.0, 0.0], [0.0, 1.0]])
    assert len(support_enumeration(a, a)) == 3


@pytest.mark.skipif(not (RUNS / "fashion-test-42/cross_play.json").is_file(), reason="saved cross-play not available")
def test_empirical_game_of_the_saved_runs_is_consistent():
    game = game_analysis.empirical_game(RUNS)
    assert len(game["strategies"]) == 9 and np.array(game["pooled"]["mean_payoff_generator"]).shape == (9, 9)
    for group, values in game["within_condition"].items():
        for item in values["by_seed"]:
            assert item["equilibria"] >= 1
            assert item["final_pair_exploitability"] >= 0.0
    # A dominated point has a dominator that is at least as good on every objective.
    by_name = {p["strategy"]: p for p in game["pareto"]}
    for point in game["pareto"]:
        for other in point["dominated_by"]:
            better = by_name[other]
            assert better["fool_rate"] >= point["fool_rate"] and better["ffd"] <= point["ffd"]
    assert any(p["pareto"] for p in game["pareto"])
