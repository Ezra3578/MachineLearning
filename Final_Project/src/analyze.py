"""Summarize Team 3's saved runs and rebuild the report figures."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from . import game_analysis
from .plotting import subplots

SEEDS = (42, 43, 44)
GROUPS = ("dqn-one", "dqn-two", "fixed-two")
ABLATIONS = ("classical-one", "corruption-one")
ROLES = {"generator": "clipped", "smallcnn": "replay", "vanilla": "replay", "mlp": "replay",
         "residual": "replay", "classical": "replay", "classical_scaled": "replay",
         "evaluator": "highest_error"}
# Runs of the extended stage. They are optional: the aggregates are built only when every seed exists.
EXTENDED_GROUPS = ("dqn-four", "classical-scaled-one")
EXTRA_SEEDS = (45, 46, 47)
DETECTOR_COUNT = {"dqn-one": 1, "dqn-two": 2, "dqn-four": 4}
COLORS = {"dqn-one": "#117a70", "dqn-two": "#244aa5", "fixed-two": "#9d4b1d", "dqn-four": "#7a3b9d"}
LABELS = {"dqn-one": "DQN × 1", "dqn-two": "DQN × 2", "fixed-two": "Fixed × 2", "dqn-four": "DQN × 4"}
ARMS = ("real_only", "real_and_synthetic", "real_and_resampled_real")

def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_sd(values) -> dict:
    values = list(values)
    observed = [value for value in values if value is not None]
    return {"mean": fmean(observed) if observed else None,
            "sd": stdev(observed) if len(observed) > 1 else (0.0 if observed else None),
            "by_seed": values}


def aggregate(records: list[dict]) -> dict:
    return {key: mean_sd(row[key] for row in records) for key in records[0]}


def window(rows: list[dict]) -> dict:
    result = {
        name: fmean(row["metrics"][name] for row in rows)
        for name in ("fool_rate", "detector_accuracy", "near_repeat_rate", "detector_disagreement",
                     "audit_error", "latent_spread")
    }
    for role in rows[0]["actions"]:
        actions = Counter(row["actions"][role] for row in rows)
        result[f"action_{role}"] = actions[ROLES[role]] / len(rows)
        result[f"reward_{role}"] = fmean(row["rewards"][role] for row in rows)
    return result


def log_rows(directory: Path) -> list[dict]:
    with (directory / "rounds.jsonl").open(encoding="utf-8") as src:
        rows = [json.loads(line) for line in src]
    summary = read(directory / "summary.json")
    if [row["round"] for row in rows] != list(range(1, summary["rounds"] + 1)):
        raise ValueError(f"Missing or nonconsecutive rounds in {directory}")
    return rows


def present_extended(root: Path) -> tuple[str, ...]:
    """Extended groups whose three seeds are all archived under root/experiments."""
    return tuple(
        group for group in EXTENDED_GROUPS
        if all((root / "experiments" / f"{group}-{seed}" / "summary.json").is_file() for seed in SEEDS)
    )


def training_summary(root: Path, only: tuple[str, ...] | None = None) -> dict:
    groups = {}
    for group in only or (*GROUPS, *ABLATIONS, *present_extended(root)):
        paths = [root / "experiments" / f"{group}-{seed}" for seed in SEEDS]
        rows = [log_rows(path) for path in paths]
        if len({len(run) for run in rows}) != 1:
            raise ValueError(f"Unequal run lengths in {group}")
        rounds = len(rows[0])
        groups[group] = {
            "first_1000": aggregate([window(run[:1000]) for run in rows]),
            "last_1000": aggregate([window(run[-1000:]) for run in rows]),
            "first_500": aggregate([window(run[:500]) for run in rows]),
            "last_500": aggregate([window(run[-500:]) for run in rows]),
            "matching_ablation_window": aggregate([window(run[500:1000] or run) for run in rows]),  # short test runs
            "windows": [
                {"end": end, **aggregate([window(run[end - 250:end]) for run in rows])}
                for end in range(250, rounds + 1, 250)
            ],
            "seconds_per_round": mean_sd(read(path / "summary.json")["seconds_per_round"] for path in paths),
            "peak_mib": mean_sd(read(path / "summary.json")["peak_reserved_mib"] for path in paths),
        }
    return groups


def summarize_pair(payload: dict, generator: str, action: str, detector_prefix: str) -> dict:
    row = next(item for item in payload["cross_play"]
               if item["generator"] == generator and item["action"] == action)
    names = [name for name in payload["real_acceptance"] if name.startswith(detector_prefix)]
    return {
        "fool_rate": fmean(row["fool_rate"][name] for name in names),
        "balanced_accuracy": fmean(row["balanced_accuracy"][name] for name in names),
        "auc": fmean(row["auc"][name] for name in names),
    }


def cross_summary(root: Path, split: str, groups: tuple[str, ...] = GROUPS,
                  pattern: str = "fashion-{split}-{seed}") -> dict:
    payloads = [read(root / pattern.format(split=split, seed=seed) / "cross_play.json") for seed in SEEDS]
    checkpoints = (1000, 3000, 6000)
    result = {"quality": {}, "cross_play": {}}
    for group in ("warm_start_w5", *groups):
        rounds = (0,) if group == "warm_start_w5" else checkpoints
        for step in rounds:
            for action in ("normal", "clipped"):
                key = f"{group}/{step}/{action}"
                quality, classes = [], []
                for seed, payload in zip(SEEDS, payloads):
                    name = group if step == 0 else f"{group}-{seed}/checkpoint_{step:08d}"
                    row = next(item for item in payload["cross_play"]
                               if item["generator"] == name and item["action"] == action)
                    counts = np.array(row["predicted_class_counts"])
                    proportions = counts / counts.sum()
                    appeared = proportions[proportions > 0]
                    stats = {"ffd": row["ffd"], "feature_spread": row["feature_spread"],
                             "top_class_share": float(proportions.max()),
                             "normalized_class_entropy": float(-(appeared * np.log(appeared)).sum() / np.log(10)),
                             "classes_present": int(np.count_nonzero(counts))}
                    if step:
                        stats["audit_precision"] = row["reconstruction_audit"]["precision_highest_error"]
                    quality.append(stats)
                    classes.append(proportions)
                result["quality"][key] = {**aggregate(quality), "class_shares": np.mean(classes, axis=0).tolist()}
                targets = {}
                for target in ("reserved_w5_critic", *groups):
                    for end in ((0,) if target == "reserved_w5_critic" else checkpoints):
                        per_seed = []
                        for seed, payload in zip(SEEDS, payloads):
                            name = group if step == 0 else f"{group}-{seed}/checkpoint_{step:08d}"
                            prefix = target if not end else f"{target}-{seed}/checkpoint_{end:08d}/"
                            per_seed.append(summarize_pair(payload, name, action, prefix))
                        targets[f"{target}/{end}"] = aggregate(per_seed)
                result["cross_play"][key] = targets
    return result


def ablation_summary(root: Path, groups: tuple[str, ...] = ("dqn-one", *ABLATIONS),
                     pattern: str = "ablation-test-{seed}") -> dict:
    payloads = [read(root / pattern.format(seed=seed) / "cross_play.json") for seed in SEEDS]
    results = {}
    for group in groups:
        stats = []
        for seed, payload in zip(SEEDS, payloads):
            name = f"{group}-{seed}/checkpoint_00001000"
            row = next(item for item in payload["cross_play"]
                       if item["generator"] == name and item["action"] == "normal")
            stats.append({
                "ffd": row["ffd"],
                **summarize_pair(payload, name, "normal", f"{name}/"),
                "common_smallcnn_auc": summarize_pair(
                    payload, name, "normal", f"dqn-one-{seed}/checkpoint_00001000/"
                )["auc"],
                "reserved_auc": row["auc"]["reserved_w5_critic"],
                "reserved_fool_rate": row["fool_rate"]["reserved_w5_critic"],
            })
        results[group] = aggregate(stats)
    return results


def medical_summary(root: Path, folders: list[str] | None = None) -> dict:
    folders = folders or [f"medical-{seed}" for seed in SEEDS]
    evaluations = [read(root / folder / "medical.json") for folder in folders]
    return {
        "results": {
            name: aggregate([{metric: values["results"][name][metric]
                              for metric in ("auc", "sensitivity", "specificity", "ppv", "npv")}
                             for values in evaluations])
            for name in (*ARMS, "independent_realism_detector")
        },
        "label_agreement": aggregate([data["results"]["real_only"]["synthetic_label_agreement_by_class"]
                                      for data in evaluations]),
        "realism_by_class": aggregate([{label: data["results"]["independent_realism_detector"][f"class_{label}_auc"]
                                       for label in ("0", "1")} for data in evaluations]),
        "paired_auc_ci": [eval_result["paired_test_auc_difference_95ci"] for eval_result in evaluations],
        "paired_auc_delta": {
            arm: mean_sd(result["results"]["real_and_synthetic"]["auc"] - result["results"][arm]["auc"]
                         for result in evaluations)
            for arm in ("real_only", "real_and_resampled_real")
        },
    }


def six_seed_summary(root: Path) -> dict | None:
    """Learned against fixed two-detector games over seeds 42-47, with a bootstrap interval.

    Returns None unless seeds 45-47 of both conditions are archived (experiment E4).
    """
    pair = ("dqn-two", "fixed-two")
    seeds = (*SEEDS, *EXTRA_SEEDS)
    if not all((root / "experiments" / f"{group}-{seed}" / "summary.json").is_file()
               for group in pair for seed in EXTRA_SEEDS):
        return None
    keys = ("detector_accuracy", "fool_rate", "reward_evaluator", "action_generator")
    late = {group: [window(log_rows(root / "experiments" / f"{group}-{seed}")[-1000:]) for seed in seeds]
            for group in pair}
    result = {"seeds": seeds, "groups": {group: aggregate([{key: w[key] for key in keys} for w in rows])
                                         for group, rows in late.items()}}
    rng = np.random.default_rng(0)
    differences = {}
    for key in keys:
        a = np.array([w[key] for w in late["dqn-two"]])
        b = np.array([w[key] for w in late["fixed-two"]])
        boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
        differences[key] = {"mean_difference": float(a.mean() - b.mean()),
                            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    result["difference_dqn_minus_fixed"] = differences
    return result


def baseline_w1_summary(path: Path) -> dict:
    """Workshop 1 classifiers per condition and round, averaged over seeds."""
    grouped: dict[str, list[dict]] = {}
    for name, result in read(path)["generators"].items():
        if name == "warm_start_w5":
            key = "warm_start_w5/0"
        else:
            run, checkpoint = name.split("/")
            key = f"{run.rsplit('-', 1)[0]}/{int(checkpoint.split('_')[-1])}"
        grouped.setdefault(key, []).append(result)
    summary = {}
    for key, results in grouped.items():
        summary[key] = {
            feature_set: {
                classifier: aggregate([
                    {f"{split}_{metric}": result[feature_set][classifier][split][metric]
                     for split in ("val", "test") for metric in ("auc", "balanced_accuracy")}
                    for result in results
                ]) for classifier in results[0][feature_set]
            } for feature_set in results[0]
        }
    return summary


def extended_medical_folders(root: Path) -> dict[int, list[str]] | None:
    """Folders of the medical evaluations for the generators 42, 43 and 44, if all are archived."""
    folders = {42: [f"medical-{seed}" for seed in SEEDS]}
    for generator in (43, 44):
        folders[generator] = [f"medical-gen{generator}-{seed}" for seed in SEEDS]
    if all((root / folder / "medical.json").is_file() for names in folders.values() for folder in names):
        return folders
    return None


def medical_generators_summary(root: Path, folders: dict[int, list[str]]) -> dict:
    """Three medical generators x three classifier seeds: per generator and pooled."""
    per_generator = {str(generator): medical_summary(root, names) for generator, names in folders.items()}
    pooled = medical_summary(root, [name for names in folders.values() for name in names])
    return {"generators": per_generator, "pooled": pooled}


def scaling_summary(training: dict, main_test: dict, four_test: dict) -> dict:
    """Late-training and offline results for 1, 2 and 4 detectors (test split, normal latents)."""
    rows = {}
    for group, cross in (("dqn-one", main_test), ("dqn-two", main_test), ("dqn-four", four_test)):
        quality = cross["quality"][f"{group}/6000/normal"]
        play = cross["cross_play"][f"{group}/6000/normal"]
        late = training[group]["last_1000"]
        rows[group] = {
            "detectors": DETECTOR_COUNT[group],
            "late_balanced_accuracy": late["detector_accuracy"],
            "late_fool_rate": late["fool_rate"],
            "late_disagreement": late["detector_disagreement"],
            "self_fool_rate": play[f"{group}/6000"]["fool_rate"],
            "self_auc": play[f"{group}/6000"]["auc"],
            "w5_fool_rate": play["reserved_w5_critic/0"]["fool_rate"],
            "w5_auc": play["reserved_w5_critic/0"]["auc"],
            "ffd": quality["ffd"], "entropy": quality["normalized_class_entropy"],
            "seconds_per_round": training[group]["seconds_per_round"],
            "peak_mib": training[group]["peak_mib"],
        }
    return rows


def plot_scaling(scaling: dict, destination: Path) -> None:
    counts = [scaling[group]["detectors"] for group in DETECTOR_COUNT]
    panels = (
        ("late_balanced_accuracy", "Late detector BA", 100, "#117a70"),
        ("self_fool_rate", "Acceptance by own detectors", 100, "#244aa5"),
        ("w5_fool_rate", "Acceptance by W5 critic", 100, "#9d4b1d"),
        ("ffd", "Fréchet distance (test)", 1, "#555555"),
        ("seconds_per_round", "Milliseconds per round", 1000, "#7a3b9d"),
        ("peak_mib", "Peak memory (MiB)", 1, "#a58a17"),
    )
    fig, axes = subplots(2, 3, figsize=(9.2, 5.0), sharex=True, layout="constrained")
    for ax, (key, title, scale, color) in zip(axes.flat, panels):
        values = [scaling[group][key] for group in DETECTOR_COUNT]
        nan = float("nan")  # peak memory is not recorded on CPU
        ax.errorbar(counts, [scale * v["mean"] if v["mean"] is not None else nan for v in values],
                    [scale * v["sd"] if v["sd"] is not None else nan for v in values],
                    marker="o", color=color, capsize=3)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(counts)
        ax.grid(alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("Number of detectors")
    fig.savefig(destination)
    plt.close(fig)


def plot_windows(groups: dict, panels: list[tuple[str, str]], destination: Path,
                 plotted: tuple[str, ...] = GROUPS) -> None:
    fig, axes = subplots(2, 2, figsize=(9.2, 5.8), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        for group in plotted:
            windows = groups[group]["windows"]
            if key not in windows[0]:
                continue
            x = np.array([record["end"] for record in windows])
            means = np.array([record[key]["mean"] for record in windows])
            spread = np.array([record[key]["sd"] for record in windows])
            ax.plot(x, means, label=LABELS[group], color=COLORS[group], lw=1.8)
            ax.fill_between(x, means - spread, means + spread, color=COLORS[group], alpha=.12)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("End of 250-round window")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(plotted), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(destination)
    plt.close(fig)


def plot_cross_play(cross: dict, destination: Path) -> None:
    checkpoints = (1000, 3000, 6000)
    fig, axes = subplots(1, 3, figsize=(9.2, 3.25), sharey=True, layout="constrained")
    for ax, group in zip(axes, GROUPS):
        values = [
            [cross["cross_play"][f"{group}/{step}/normal"][f"{group}/{end}"]["fool_rate"]["mean"]
             for end in checkpoints] + [
                cross["cross_play"][f"{group}/{step}/normal"]["reserved_w5_critic/0"]["fool_rate"]["mean"]
            ] for step in checkpoints
        ]
        image = ax.imshow(values, cmap="cividis", vmin=0, vmax=1, aspect="auto")
        for (i, j), val in np.ndenumerate(values):
            ax.text(j, i, f"{val:.2f}", va="center", ha="center", fontsize=9,
                    color="white" if val < .56 else "black")
        ax.set_xticks(range(4), ["1k", "3k", "6k", "W5"])
        ax.set_yticks(range(3), ["1k", "3k", "6k"])
        ax.set_title(LABELS[group])
        ax.set_xlabel("Detector round")
    axes[0].set_ylabel("Generator round")
    fig.colorbar(image, ax=axes, shrink=.75, label="Synthetic acceptance")
    fig.savefig(destination)
    plt.close(fig)


def plot_opponent_architectures(root: Path, destination: Path) -> None:
    stages = (1000, 3000, 6000)
    payloads = [read(root / f"fashion-test-{seed}" / "cross_play.json") for seed in SEEDS]
    fig, axes = subplots(1, 2, figsize=(8.4, 3.7), sharey=True, layout="constrained")
    for ax, role in zip(axes, ("smallcnn", "vanilla")):
        values = np.empty((3, 3))
        for i, gen_step in enumerate(stages):
            for j, det_step in enumerate(stages):
                values[i, j] = fmean(
                    summarize_pair(payload, f"dqn-two-{seed}/checkpoint_{gen_step:08d}", "normal",
                                   f"dqn-two-{seed}/checkpoint_{det_step:08d}/{role}")["auc"]
                    for seed, payload in zip(SEEDS, payloads)
                )
        image = ax.imshow(values, cmap="cividis", vmin=0, vmax=1, aspect="auto")
        for (i, j), score in np.ndenumerate(values):
            ax.text(j, i, f"{score:.2f}", va="center", ha="center", fontsize=10,
                    color="white" if score < .56 else "black")
        ax.set_xticks(range(3), ["1k", "3k", "6k"])
        ax.set_yticks(range(3), ["1k", "3k", "6k"])
        ax.set_title({"smallcnn": "SmallCNN (W2)", "vanilla": "Strided CNN (W5)"}[role])
        ax.set_xlabel("Detector round")
    axes[0].set_ylabel("Generator round")
    fig.colorbar(image, ax=axes, shrink=.75, label="ROC-AUC")
    fig.savefig(destination)
    plt.close(fig)


def plot_quality(cross: dict, destination: Path) -> None:
    fig, axes = subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    stages = (1000, 3000, 6000)
    for group in GROUPS:
        for style, action in (("-", "normal"), ("--", "clipped")):
            rows = [cross["quality"][f"{group}/{step}/{action}"] for step in stages]
            for ax, measure in zip(axes, ("ffd", "normalized_class_entropy")):
                ax.plot(stages, [row[measure]["mean"] for row in rows], ls=style, marker="o",
                        color=COLORS[group], label=f"{LABELS[group]} · {action}")
    for ax, measure, title in zip(axes, ("ffd", "normalized_class_entropy"),
                                  ("Fréchet Fashion-MNIST distance", "Normalized predicted-class entropy")):
        ax.axhline(cross["quality"]["warm_start_w5/0/normal"][measure]["mean"],
                   color="#555555", ls=":", label="W5 start · normal")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Training round")
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    fig.savefig(destination)
    plt.close(fig)


def plot_class_mix(cross: dict, destination: Path) -> None:
    fig, ax = subplots(figsize=(8.5, 3.5), layout="constrained")
    names = ("T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot")
    x = np.arange(len(names))
    for index, (key, label, color) in enumerate((
        ("warm_start_w5/0/normal", "W5 start", "#666666"),
        *((f"{group}/6000/normal", LABELS[group], COLORS[group]) for group in GROUPS),
    )):
        shares = cross["quality"][key]["class_shares"]
        ax.bar(x + (index - 1.5) * .19, shares, .18, label=label, color=color)
    ax.axhline(.1, color="#333333", lw=.8, ls=":")
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("Predicted share")
    ax.legend(frameon=False, ncol=4)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(destination)
    plt.close(fig)


def plot_samples(root: Path, destination: Path) -> None:
    path = root / "fashion-test-42"
    rows = read(path / "cross_play.json")["sample_rows"]
    grid = plt.imread(path / "samples.png")
    names = {
        "real": "Real test",
        "warm_start_w5": "W5 start",
        "dqn-one-42/checkpoint_00006000": "DQN × 1, 6k",
        "dqn-two-42/checkpoint_00001000": "DQN × 2, 1k",
        "dqn-two-42/checkpoint_00006000": "DQN × 2, 6k",
        "fixed-two-42/checkpoint_00006000": "Fixed × 2, 6k",
    }
    fig, axes = subplots(len(names), figsize=(7.1, 4.6), layout="constrained")
    for ax, (key, label) in zip(axes, names.items()):
        offset = 2 + rows.index(key) * 30  # torchvision grid uses two pixels of padding.
        ax.imshow(grid[offset:offset + 28, 2:-2], interpolation="nearest")
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(destination)
    plt.close(fig)


def plot_medical(medical: dict, destination: Path) -> None:
    fig, ax = subplots(figsize=(8.3, 3.2), layout="constrained")
    for idx, (arm, ci_key, label) in enumerate((
        ("real_only", "synthetic_minus_real_only", "Synthetic vs. real only"),
        ("real_and_resampled_real", "synthetic_minus_matched_real", "Synthetic vs. matched real"),
    )):
        for k, (seed, delta, interval) in enumerate(zip(
            SEEDS, medical["paired_auc_delta"][arm]["by_seed"], medical["paired_auc_ci"]
        )):
            lower, upper = interval[ci_key]
            y = 6 - (idx * 4 + k)
            color = ("#244aa5", "#117a70")[idx]
            ax.hlines(y, lower, upper, color=color, lw=1.6)
            ax.plot(delta, y, "o", color=color, label=label if k == 0 else None)
    ax.set_yticks([6, 5, 4, 2, 1, 0], [str(seed) for seed in (*SEEDS, *SEEDS)])
    ax.axvline(0, color="#555555", ls="--")
    ax.set_ylabel("Classifier seed")
    ax.set_xlabel("Test ROC-AUC difference (synthetic arm minus control)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.17), ncol=2, fontsize=8)
    ax.grid(axis="x", alpha=.22)
    fig.savefig(destination)
    plt.close(fig)


def plot_seed_trajectories(training: dict, destination: Path) -> None:
    fig, axes = subplots(3, 3, figsize=(9, 6.4), sharex=True, sharey="row", layout="constrained")
    for column, group in enumerate(GROUPS):
        data = training[group]["windows"]
        axes[0, column].set_title(LABELS[group])
        for row, (key, title) in enumerate((
            ("detector_accuracy", "Detector BA"), ("fool_rate", "Acceptance"),
            ("reward_evaluator", "Audit precision"),
        )):
            ax = axes[row, column]
            for index, (seed, color) in enumerate(zip(SEEDS, ("#244aa5", "#9d4b1d", "#117a70"))):
                ax.plot([r["end"] for r in data], [r[key]["by_seed"][index] for r in data], label=str(seed),
                        color=color, lw=1.2)
            if column == 0:
                ax.set_ylabel(title, fontsize=9)
            if row == 2:
                ax.axhline(0.25, color="#555555", lw=.8, ls=":")
            ax.grid(alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    axes[0, -1].legend(frameon=False, ncol=3, fontsize=8)
    fig.savefig(destination)
    plt.close(fig)


def plot_medical_roc(root: Path, destination: Path) -> None:
    from sklearn.metrics import roc_curve

    fig, axes = subplots(1, 3, figsize=(9.2, 3.35), sharex=True, sharey=True, layout="constrained")
    for seed, ax in zip(SEEDS, axes):
        folder = root / f"medical-{seed}"
        outcomes = read(folder / "medical.json")["results"]
        with np.load(folder / "test_scores.npz") as data:
            for arm, label, color in zip(ARMS, ("Real only", "Real + synthetic", "Matched real"),
                                         ("#244aa5", "#9d4b1d", "#117a70")):
                fpr, tpr, _ = roc_curve(data["labels"], data[arm])
                ax.plot(fpr, tpr, label=label, color=color)
                ax.plot(1 - outcomes[arm]["specificity"], outcomes[arm]["sensitivity"], "o", ms=4,
                        color=color)
        ax.set_title(f"Seed {seed}")
        ax.set_xlim(0, .55)
        ax.set_ylim(.72, 1.008)
        ax.set_xlabel("False positive rate")
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Sensitivity")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=7)
    fig.savefig(destination)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="root with experiment logs and evaluation outputs")
    parser.add_argument("destination", type=Path, help="directory for aggregate metrics and figures")
    args = parser.parse_args()
    groups = training_summary(args.runs)
    cross = {split: cross_summary(args.runs, split) for split in ("val", "test")}
    ablations = ablation_summary(args.runs)
    medical = medical_summary(args.runs)
    args.destination.mkdir(parents=True, exist_ok=True)
    metrics = {"seeds": SEEDS, "training": groups, "fashion": cross,
               "ablations": ablations, "medical": medical}
    # Extended stage (optional keys: absent when the runs are not archived, so the
    # metrics of the reported experiments do not change).
    four_pattern = "fashion-{split}-four-{seed}"
    four = {split: cross_summary(args.runs, split, ("dqn-four",), four_pattern)
            for split in ("val", "test")
            if all((args.runs / four_pattern.format(split=split, seed=seed) / "cross_play.json").is_file()
                   for seed in SEEDS)}
    if "dqn-four" in groups and "test" in four:
        metrics["fashion_four"] = four
        metrics["scaling"] = scaling_summary(groups, cross["test"], four["test"])
    scaled_pattern = "ablation-extended-test-{seed}"
    if "classical-scaled-one" in groups and all(
            (args.runs / scaled_pattern.format(seed=seed) / "cross_play.json").is_file() for seed in SEEDS):
        metrics["ablations_extended"] = ablation_summary(
            args.runs, ("dqn-one", "classical-one", "classical-scaled-one"), scaled_pattern)
    analysis = game_analysis.summarize(args.runs)
    if analysis:
        metrics["game_analysis"] = analysis
    six = six_seed_summary(args.runs)
    if six:
        metrics["six_seeds"] = six
    baseline = args.runs / "baseline-w1" / "baseline_w1.json"
    if baseline.is_file():
        metrics["baseline_w1"] = baseline_w1_summary(baseline)
    medical_folders = extended_medical_folders(args.runs)
    if medical_folders:
        metrics["medical_generators"] = medical_generators_summary(args.runs, medical_folders)
    (args.destination / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_windows(groups, [("fool_rate", "Synthetic acceptance"), ("detector_accuracy", "Mean detector balanced accuracy"),
                          ("reward_evaluator", "Audit precision"), ("near_repeat_rate", "Within-batch near repeats")],
                 args.destination / "learning.pdf")
    plot_windows(groups, [("action_generator", "Generator chooses clipped noise"),
                          ("action_smallcnn", "SmallCNN chooses replay"),
                          ("action_vanilla", "Vanilla detector chooses replay"),
                          ("action_evaluator", "Evaluator chooses highest error")],
                 args.destination / "actions.pdf")
    plot_windows(groups, [("reward_generator", "Generator reward"),
                          ("reward_smallcnn", "SmallCNN within-round accuracy gain"),
                          ("reward_vanilla", "Vanilla within-round accuracy gain"),
                          ("detector_disagreement", "Detectors disagree on synthetic")],
                 args.destination / "rewards.pdf")
    plot_cross_play(cross["test"], args.destination / "cross_play.pdf")
    plot_opponent_architectures(args.runs, args.destination / "opponents.pdf")
    plot_quality(cross["test"], args.destination / "quality.pdf")
    plot_class_mix(cross["test"], args.destination / "garment_mix.pdf")
    plot_samples(args.runs, args.destination / "fashion_samples.pdf")
    plot_medical(medical, args.destination / "medical_deltas.pdf")
    plot_seed_trajectories(groups, args.destination / "seed_trajectories.pdf")
    plot_medical_roc(args.runs, args.destination / "medical_roc.pdf")
    if "scaling" in metrics:
        plot_scaling(metrics["scaling"], args.destination / "scaling.pdf")
        plot_windows(groups, [("action_smallcnn", "SmallCNN chooses replay"),
                              ("action_vanilla", "Strided detector chooses replay"),
                              ("action_mlp", "MLP detector chooses replay"),
                              ("action_residual", "Residual detector chooses replay")],
                     args.destination / "actions_four.pdf", ("dqn-four",))
    game_analysis.plot_all(analysis, args.runs, args.destination)


if __name__ == "__main__":
    main()
