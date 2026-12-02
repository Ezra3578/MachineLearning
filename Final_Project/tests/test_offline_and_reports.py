"""Offline evaluation with four detectors, the Workshop 1 baseline and the saved-results rebuild."""

import hashlib
import json
import shutil
import subprocess
import sys

import pytest
import torch

from Final_Project.src import analyze, baseline_w1, report_tables
from Final_Project.src.evaluate import evaluate
from Final_Project.src.train import main as train_main

from .conftest import REPO_ROOT, needs_data

CPU = torch.device("cpu")
PROJECT = REPO_ROOT / "Final_Project"
needs_references = pytest.mark.skipif(
    not (REPO_ROOT / "Workshop_2/checkpoints/model_best.pt").is_file()
    or not (REPO_ROOT / "Workshop_5/checkpoints/gan_wgan_best.pt").is_file(),
    reason="Workshop 2 and 5 checkpoints not available",
)


def short_run(path, *options) -> None:
    train_main(["--device", "cpu", "--rounds", "3", "--checkpoint-every", "3", "--out-dir", str(path), *options])


@needs_data
@needs_references
def test_cross_play_with_four_detectors(tmp_path):
    short_run(tmp_path / "four", "--detectors", "4")
    out = tmp_path / "cross"
    evaluate([tmp_path / "four/checkpoint_00000003.pt"], CPU, "val", 16, 42, None, out)
    payload = json.loads((out / "cross_play.json").read_text(encoding="utf-8"))
    detectors = [name for name in payload["real_acceptance"] if name != "reserved_w5_critic"]
    assert sorted(name.split("/")[-1] for name in detectors) == ["mlp", "residual", "smallcnn", "vanilla"]
    assert {row["generator"] for row in payload["cross_play"]} == {"warm_start_w5", "four/checkpoint_00000003"}
    for row in payload["cross_play"]:
        assert set(row["auc"]) == set(payload["real_acceptance"])
        assert all(0.0 <= value <= 1.0 for value in row["auc"].values())


@needs_data
def test_w1_baseline_on_one_checkpoint(tmp_path):
    short_run(tmp_path / "run", "--detectors", "1")
    out = tmp_path / "baseline"
    payload = baseline_w1.run([tmp_path / "run/checkpoint_00000003.pt"], out, examples=64, train_examples=256,
                              seed=42, warm_start=False, device=CPU)
    assert (out / "baseline_w1.json").is_file()
    result = payload["generators"]["run/checkpoint_00000003"]
    assert set(result) == set(baseline_w1.FEATURE_SETS)
    for classifiers in result.values():
        assert set(classifiers) == set(baseline_w1.CLASSIFIERS)
        for splits in classifiers.values():
            for split in ("val", "test"):
                assert 0.0 <= splits[split]["auc"] <= 1.0 and 0.0 <= splits[split]["balanced_accuracy"] <= 1.0


@pytest.mark.skipif(not (PROJECT / "results/figures/metrics.json").is_file(), reason="saved metrics not available")
def test_tables_are_built_from_the_saved_metrics(tmp_path):
    metrics = analyze.read(PROJECT / "results/figures/metrics.json")
    runs = PROJECT / "results/runs"
    report_tables.build_fashion_tables(metrics, tmp_path)
    report_tables.build_medical_tables(metrics, runs, tmp_path)
    report_tables.build_extended_tables(metrics, tmp_path)
    report_tables.build_game_tables(metrics, tmp_path)
    report_tables.build_macros(metrics, tmp_path)
    names = {path.stem for path in tmp_path.glob("*.tex")}
    assert {"windows", "actions", "audit", "quality", "external", "ablation", "recovery", "medical"} <= names
    macros = (tmp_path / "macros.tex").read_text(encoding="utf-8")
    assert r"\newcommand{\LateBaDqnTwo}{61.5}" in macros and r"\newcommand{\LateBaFixedTwo}{61.4}" in macros
    # The extended tables exist because the extended runs are archived with the saved metrics.
    assert {"scaling", "six_seeds", "medical_generators", "baseline_w1", "empirical_game", "robustness"} <= names


@pytest.mark.slow
@pytest.mark.skipif(not (PROJECT / "results/runs/experiments").is_dir(), reason="saved runs not available")
def test_saved_stage_rebuilds_the_archived_metrics(tmp_path):
    subprocess.run([sys.executable, "-m", "Final_Project.src.analyze", str(PROJECT / "results/runs"), str(tmp_path)],
                   cwd=REPO_ROOT, check=True)
    rebuilt = hashlib.sha256((tmp_path / "metrics.json").read_bytes()).hexdigest()
    saved = hashlib.sha256((PROJECT / "results/figures/metrics.json").read_bytes()).hexdigest()
    assert rebuilt == saved


@pytest.mark.slow
@needs_data
@needs_references
def test_four_detector_aggregation_and_scaling_summary(tmp_path):
    """Miniature extended stage: three seeds of a 4-detector run, evaluated and aggregated."""
    runs = tmp_path / "runs"
    for seed in analyze.SEEDS:
        folder = runs / "experiments" / f"dqn-four-{seed}"
        short_run(folder, "--detectors", "4", "--seed", str(seed))
        for step in (1000, 3000, 6000):  # the aggregation expects the checkpoints of the real runs
            shutil.copy(folder / "checkpoint_00000003.pt", folder / f"checkpoint_{step:08d}.pt")
        paths = [folder / f"checkpoint_{step:08d}.pt" for step in (1000, 3000, 6000)]
        evaluate(paths, CPU, "test", 16, 42, None, runs / f"fashion-test-four-{seed}")
    assert analyze.present_extended(runs) == ("dqn-four",)
    four = analyze.cross_summary(runs, "test", ("dqn-four",), "fashion-{split}-four-{seed}")
    assert "dqn-four/6000/normal" in four["quality"]
    assert set(four["cross_play"]["dqn-four/6000/normal"]) >= {"dqn-four/6000", "reserved_w5_critic/0"}
    training = analyze.training_summary(runs, ("dqn-four",))
    assert training["dqn-four"]["last_1000"]["detector_disagreement"]["mean"] is not None
    def renamed(cross, group):  # stand-ins for the one- and two-detector runs
        return json.loads(json.dumps(cross).replace("dqn-four", group))

    main = {part: {**renamed(four, "dqn-one")[part], **renamed(four, "dqn-two")[part]}
            for part in ("quality", "cross_play")}
    scaling = analyze.scaling_summary({**training, "dqn-one": training["dqn-four"], "dqn-two": training["dqn-four"]},
                                      main, four)
    assert scaling["dqn-four"]["detectors"] == 4
    report_tables.build_extended_tables({"scaling": scaling}, tmp_path)
    assert r"\toprule" in (tmp_path / "scaling.tex").read_text(encoding="utf-8")
