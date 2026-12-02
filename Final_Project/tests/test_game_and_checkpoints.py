"""Short CPU games, checkpoint round trips, log recovery and resumption."""

import json

import pytest
import torch

from Final_Project.src.environment.learning import STATE_KEYS, Game
from Final_Project.src.learning_run import recover_log, save_checkpoint
from Final_Project.src.train import main as train_main

from .conftest import needs_data

CPU = torch.device("cpu")


def config(**changes) -> dict:
    base = {"dataset": "fashion", "mode": "dqn", "seed": 42, "batch_size": 32, "detector": "neural",
            "detectors": 2, "generator": "gan", "data_root": None}
    return {**base, **changes}


def normalized(path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("seconds", None)  # timing is not deterministic
    return rows


@needs_data
def test_three_rounds_of_the_fashion_game(repo_root, fashion_data):
    game = Game(fashion_data, config(), repo_root, CPU)
    records = [game.step()[0] for _ in range(3)]
    assert [row["round"] for row in records] == [1, 2, 3]
    assert set(records[0]["metrics"]) == set(STATE_KEYS)
    assert set(records[0]["actions"]) == {"smallcnn", "vanilla", "evaluator", "generator"}
    # Replay needs a previous batch: both detectors can only use the current one in round 1.
    assert records[0]["actions"]["smallcnn"] == records[0]["actions"]["vanilla"] == "current"
    for row in records:
        assert all(0.0 <= row["metrics"][key] <= 1.0 for key in ("fool_rate", "near_repeat_rate", "detector_accuracy"))
        assert -1.0 <= row["rewards"]["smallcnn"] <= 1.0
        assert 0.0 <= row["rewards"]["evaluator"] <= 1.0
        assert all(loss == loss for loss in row["model_losses"].values())
    assert game.observation.shape == (len(STATE_KEYS),)


@needs_data
@pytest.mark.parametrize("changes", [
    {"mode": "fixed"},
    {"detectors": 1},
    {"detectors": 4},
    {"detectors": 1, "detector": "classical"},
    {"detectors": 1, "detector": "classical-scaled"},
    {"detectors": 1, "generator": "corruption"},
])
def test_every_condition_runs_two_rounds(repo_root, fashion_data, changes):
    game = Game(fashion_data, config(**changes), repo_root, CPU)
    rows = [game.step()[0] for _ in range(2)]
    assert len(game.detector_agents) == changes.get("detectors", 2)
    if changes.get("mode") == "fixed":
        assert not game.policies and all(row["policy_losses"] == {} for row in rows)
        assert rows[0]["actions"]["evaluator"] == "uniform" and rows[1]["actions"]["evaluator"] == "highest_error"
    if changes.get("generator") == "corruption":
        assert "generator" not in rows[0]["actions"]


@needs_data
def test_checkpoint_round_trip_restores_the_next_round(repo_root, fashion_data, tmp_path):
    game = Game(fashion_data, config(detectors=1), repo_root, CPU)
    for _ in range(2):
        game.step()
    path = save_checkpoint(game, tmp_path)
    assert path.name == "checkpoint_00000002.pt"
    expected = game.step()[0]
    state = torch.load(path, map_location="cpu", weights_only=False)
    restored = Game(fashion_data, state["config"], repo_root, CPU, warm_start=False)
    restored.load_state_dict(state)
    assert restored.round == 2
    again = restored.step()[0]
    assert again["metrics"] == expected["metrics"] and again["rewards"] == expected["rewards"]
    assert again["actions"] == expected["actions"]


def test_recover_log_truncates_to_the_checkpoint_and_rejects_gaps(tmp_path):
    log = tmp_path / "rounds.jsonl"
    rows = [{"round": n, "x": n} for n in range(1, 8)]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"round": 8, "x"', encoding="utf-8")
    assert [row["round"] for row in recover_log(log, 5)] == [1, 2, 3, 4, 5]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 5
    gap = tmp_path / "gap.jsonl"
    gap.write_text("".join(json.dumps(row) + "\n" for row in rows if row["round"] != 3), encoding="utf-8")
    with pytest.raises(ValueError):
        recover_log(gap, 5)


@needs_data
def test_resume_from_12_to_24_rounds_matches_an_uninterrupted_run(tmp_path):
    common = ["--device", "cpu", "--mode", "dqn", "--seed", "42"]
    train_main([*common, "--rounds", "12", "--checkpoint-every", "12", "--out-dir", str(tmp_path / "split")])
    train_main(["--device", "cpu", "--mode", "dqn", "--rounds", "24",
                "--resume", str(tmp_path / "split/checkpoint_00000012.pt")])
    train_main([*common, "--rounds", "24", "--checkpoint-every", "24", "--out-dir", str(tmp_path / "whole")])
    resumed, whole = normalized(tmp_path / "split/rounds.jsonl"), normalized(tmp_path / "whole/rounds.jsonl")
    assert [row["round"] for row in resumed] == list(range(1, 25))
    assert resumed == whole
    assert (tmp_path / "split/checkpoint_00000024.pt").is_file()


def test_batch_must_divide_by_the_number_of_detectors(tmp_path):
    with pytest.raises(ValueError, match="divisible"):
        train_main(["--device", "cpu", "--detectors", "4", "--batch-size", "30", "--rounds", "1",
                    "--out-dir", str(tmp_path / "bad")])
