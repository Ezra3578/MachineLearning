"""Build report tables from the archived summary and evaluation JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analyze import ARMS, GROUPS, SEEDS, read

GROUP_NAMES = {
    "dqn-one": r"DQN $\times 1$", "dqn-two": r"DQN $\times 2$", "dqn-four": r"DQN $\times 4$",
    "fixed-two": r"Fixed $\times 2$", "classical-one": "Classical", "classical-scaled-one": "Classical, scaled",
    "corruption-one": "No GAN", "warm_start_w5": "W5 start",
}
CLASSIFIER_NAMES = {"logistic": "Logistic", "random_forest": "Random forest",
                    "hist_gradient_boosting": "HistGradientBoosting"}
FEATURE_NAMES = {"image_features": "7 image features", "pixels_pca": "Pixels, PCA"}
ARM_NAMES = {
    "real_only": "Real only", "real_and_synthetic": "Real + synthetic",
    "real_and_resampled_real": "Real + matched real",
}


def table(destination: Path, name: str, headers: list[str], rows: list[list[str]]) -> None:
    body = [r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}", r"\toprule",
            " & ".join(headers) + r" \\", r"\midrule"]
    body.extend(" & ".join(values) + r" \\" for values in rows)
    body.extend((r"\bottomrule", r"\end{tabular}"))
    (destination / f"{name}.tex").write_text("\n".join(body) + "\n", encoding="utf-8")


def estimate(summary: dict, digits: int, scale: int = 1) -> str:
    if summary["mean"] is None:
        return r"\textemdash"
    return "$" + f"{scale * summary['mean']:.{digits}f} \\pm {scale * summary['sd']:.{digits}f}$"


def build_fashion_tables(metrics: dict, destination: Path) -> None:
    training = metrics["training"]
    test = metrics["fashion"]["test"]
    windows, actions = [], []
    for group in GROUPS:
        for phase, label in (("first_1000", "Early"), ("last_1000", "Late")):
            values = training[group][phase]
            windows.append([GROUP_NAMES[group], label, *[
                estimate(values[k], 1, 100) for k in ("fool_rate", "detector_accuracy", "reward_evaluator")
            ]])
            actions.append([GROUP_NAMES[group], label, *[
                f"{values[key]['mean'] * 100:.1f}" if key in values else r"\textemdash"
                for key in ("action_generator", "action_smallcnn", "action_vanilla", "action_evaluator")
            ]])
    table(destination, "windows", ["Condition", "Window", r"Accepted (\%)", r"BA (\%)", r"Audit (\%)"], windows)
    table(destination, "actions", ["Condition", "Window", "Clipped", r"\shortstack{SmallCNN\\replay}",
                                   r"\shortstack{Vanilla\\replay}", "Top error"], actions)
    table(destination, "audit", ["Condition", "1,000", "3,000", "6,000"], [
        [GROUP_NAMES[group], *[
            estimate(test["quality"][f"{group}/{step}/normal"]["audit_precision"], 1, 100)
            for step in (1000, 3000, 6000)
        ]] for group in GROUPS
    ])
    quality_rows, external_rows = [], []
    for group in ("warm_start_w5", *GROUPS):
        for step in ((0,) if group == "warm_start_w5" else (1000, 3000, 6000)):
            quality = test["quality"][f"{group}/{step}/normal"]
            quality_rows.append([GROUP_NAMES[group], f"{step:,}", estimate(quality["ffd"], 3),
                                 estimate(quality["normalized_class_entropy"], 3),
                                 estimate(quality["feature_spread"], 3)])
        step = 0 if group == "warm_start_w5" else 6000
        scores = test["cross_play"][f"{group}/{step}/normal"]["reserved_w5_critic/0"]
        external_rows.append([GROUP_NAMES[group], estimate(scores["fool_rate"], 1, 100),
                              estimate(scores["balanced_accuracy"], 1, 100), estimate(scores["auc"], 3)])
    table(destination, "quality", ["Condition", "Round", "FFD", "Entropy", "Spread"], quality_rows)
    table(destination, "external", ["Condition", r"Accepted (\%)", r"Balanced acc. (\%)", "ROC-AUC"], external_rows)
    table(destination, "timing", ["Condition", "Milliseconds per round", "Peak MiB"], [
        [GROUP_NAMES[group], estimate(training[group]["seconds_per_round"], 1, 1000),
         estimate(training[group]["peak_mib"], 1)] for group in GROUPS
    ])
    table(destination, "ablation", ["Condition", "Self AUC", "Common CNN AUC", "W5 AUC", "FFD"], [
        [GROUP_NAMES[group], *[estimate(metrics["ablations"][group][key], 3)
                               for key in ("auc", "common_smallcnn_auc", "reserved_auc", "ffd")]]
        for group in ("dqn-one", "classical-one", "corruption-one")
    ])
    transfer_rows = []
    for group in ("warm_start_w5", *GROUPS):
        step = 0 if group == "warm_start_w5" else 6000
        key = f"{group}/{step}/normal"
        values = [metrics["fashion"][split] for split in ("val", "test")]
        transfer_rows.append([GROUP_NAMES[group],
                              *[estimate(v["quality"][key]["ffd"], 3) for v in values],
                              *[estimate(v["cross_play"][key]["reserved_w5_critic/0"]["auc"], 3)
                                for v in values]])
    table(destination, "split_check", ["Condition", "Val FFD", "Test FFD", "Val W5 AUC", "Test W5 AUC"], transfer_rows)

    noise_rows, recovery_rows = [], []
    for group in GROUPS:
        for action in ("normal", "clipped"):
            key = f"{group}/6000/{action}"
            cross = test["cross_play"][key]
            noise_rows.append([
                GROUP_NAMES[group], action, estimate(cross[f"{group}/6000"]["fool_rate"], 1, 100),
                estimate(cross["reserved_w5_critic/0"]["fool_rate"], 1, 100),
                estimate(test["quality"][key]["ffd"], 3),
            ])
        early = test["cross_play"][f"{group}/1000/normal"]
        late = test["cross_play"][f"{group}/6000/normal"]
        values = [row["fool_rate"]["by_seed"] for row in (early[f"{group}/1000"], early[f"{group}/6000"],
                                                        late[f"{group}/6000"])]
        for seed, (early_vs_early, early_vs_late, late_vs_late) in zip(SEEDS, zip(*values)):
            recovery_rows.append([GROUP_NAMES[group], str(seed), f"{100 * (early_vs_early - early_vs_late):.1f}",
                                  f"{100 * (late_vs_late - early_vs_late):.1f}"])
    table(destination, "noise", ["Condition", "Latent", r"Self (\%)", r"W5 (\%)", "FFD"], noise_rows)
    table(destination, "recovery", ["Condition", "Seed", "Detector gain (pp)", "Generator gain (pp)"], recovery_rows)


def build_medical_tables(metrics: dict, runs: Path, destination: Path) -> None:
    medical = metrics["medical"]["results"]
    table(destination, "medical", ["Training pool", "ROC-AUC", r"Sens. (\%)", r"Spec. (\%)", r"PPV (\%)", r"NPV (\%)"], [
        [ARM_NAMES[arm], *[
            estimate(medical[arm][key], 4 if key == "auc" else 1, 1 if key == "auc" else 100)
            for key in ("auc", "sensitivity", "specificity", "ppv", "npv")
        ]] for arm in ARMS
    ])
    realism_rows, confusion_rows = [], []
    for seed in SEEDS:
        data = read(runs / f"medical-{seed}" / "medical.json")["results"]
        detector = data["independent_realism_detector"]
        realism_rows.append([
            str(seed), f"{detector['auc']:.4f}", f"{detector['class_0_auc']:.4f}",
            f"{detector['class_1_auc']:.4f}", f"{detector['tp']}/624", f"{detector['tn']}/624"
        ])
        for arm in ARMS:
            values = data[arm]
            confusion_rows.append([ARM_NAMES[arm], str(seed), f"{values['validation_threshold']:.4f}",
                                   *[str(values[key]) for key in ("tp", "fp", "tn", "fn")]])
    table(destination, "realism", ["Seed", "ROC-AUC", "Normal AUC", "Pneumonia AUC",
                                  "Real accepted", "Fake rejected"], realism_rows)
    table(destination, "confusion", ["Training pool", "Seed", "Threshold", "TP", "FP", "TN", "FN"], confusion_rows)


def build_extended_tables(metrics: dict, destination: Path) -> None:
    """Tables of the extended stage. Each one is written only if its data are archived."""
    if "scaling" in metrics:
        scaling = metrics["scaling"]
        table(destination, "scaling", [
            "Detectors", r"Late BA (\%)", r"Own (\%)", r"W5 (\%)", "W5 AUC", "FFD", "ms/round", "Peak MiB",
        ], [[str(row["detectors"]), estimate(row["late_balanced_accuracy"], 1, 100),
             estimate(row["self_fool_rate"], 1, 100), estimate(row["w5_fool_rate"], 1, 100),
             estimate(row["w5_auc"], 3), estimate(row["ffd"], 3),
             estimate(row["seconds_per_round"], 1, 1000), estimate(row["peak_mib"], 0)]
            for row in scaling.values()])
    if "ablations_extended" in metrics:
        table(destination, "ablation_scaled", ["Condition", "Self AUC", "Common CNN AUC", "W5 AUC", "FFD"], [
            [GROUP_NAMES[group], *[estimate(values[key], 3) for key in ("auc", "common_smallcnn_auc",
                                                                       "reserved_auc", "ffd")]]
            for group, values in metrics["ablations_extended"].items()
        ])
    if "baseline_w1" in metrics:
        baseline = metrics["baseline_w1"]
        columns = [("warm_start_w5/0", "W5 start"), *((f"{group}/6000", GROUP_NAMES[group] + ", 6k")
                                                      for group in GROUPS)]
        columns = [(key, name) for key, name in columns if key in baseline]
        rows = []
        for feature_set in FEATURE_NAMES:
            for classifier in CLASSIFIER_NAMES:
                rows.append([FEATURE_NAMES[feature_set] + ", " + CLASSIFIER_NAMES[classifier],
                             *[estimate(baseline[key][feature_set][classifier]["test_auc"], 3) for key, _ in columns]])
        table(destination, "baseline_w1", ["Features, classifier", *[name for _, name in columns]], rows)
    if "six_seeds" in metrics:
        six = metrics["six_seeds"]
        labels = (("detector_accuracy", r"Late BA (\%)"), ("fool_rate", r"Accepted (\%)"),
                  ("reward_evaluator", r"Audit (\%)"), ("action_generator", r"Clipped (\%)"))
        rows = [[GROUP_NAMES[group], *[estimate(values[key], 1, 100) for key, _ in labels]]
                for group, values in six["groups"].items()]
        difference = six["difference_dqn_minus_fixed"]
        rows.append(["Difference", *[
            f"${100 * difference[key]['mean_difference']:+.1f}$ [{100 * difference[key]['ci95'][0]:+.1f}, "
            f"{100 * difference[key]['ci95'][1]:+.1f}]" for key, _ in labels]])
        table(destination, "six_seeds", ["Condition", *[title for _, title in labels]], rows)
    if "medical_generators" in metrics:
        generators = metrics["medical_generators"]
        rows = []
        for name, values in (*generators["generators"].items(), ("pooled", generators["pooled"])):
            results = values["results"]
            rows.append([name if name == "pooled" else f"Generator {name}",
                         estimate(results["independent_realism_detector"]["auc"], 3),
                         *[estimate(results[arm]["auc"], 4) for arm in ARMS]])
        table(destination, "medical_generators",
              ["Generator", "Realism AUC", "Real only", "Real + synthetic", "Real + matched real"], rows)


def build_game_tables(metrics: dict, destination: Path) -> None:
    """Tables of the game-theoretic and dynamic analysis (``metrics['game_analysis']``)."""
    analysis = metrics.get("game_analysis")
    if not analysis:
        return
    game = analysis.get("empirical_game")
    if game:
        rows = []
        for group, values in game["within_condition"].items():
            seeds = values["by_seed"]
            pure = sum(len(item["pure_equilibria"]) for item in seeds)
            rows.append([GROUP_NAMES[group], f"{sum(item['equilibria'] for item in seeds) / len(seeds):.1f}",
                         f"{pure}/{len(seeds)}", estimate(values["final_pair_exploitability"], 3),
                         estimate(game["pooled"]["final_pair_exploitability"][group], 3)])
        table(destination, "empirical_game",
              ["Condition", "Equilibria", "Pure (6k,6k)", "Exploit. 3 instants", "Exploit. 9 strategies"], rows)
        table(destination, "pareto", ["Strategy", "Accepted", "Detector BA", "FFD", "Pareto"], [
            [GROUP_NAMES[p["group"]] + f", {p['step'] // 1000}k", f"{100 * p['fool_rate']:.1f}",
             f"{100 * p['balanced_accuracy']:.1f}", f"{p['ffd']:.2f}", "yes" if p["pareto"] else "no"]
            for p in game["pareto"]])
    quality = analysis.get("quality_time")
    if quality:
        steps = quality["steps"]
        table(destination, "quality_time", ["Condition", *[f"{s // 1000}k" for s in steps]], [
            [GROUP_NAMES[group], *[estimate(values["measures"]["ffd"][str(s)], 2) for s in steps]]
            for group, values in quality["groups"].items()])
    robustness = analysis.get("robustness")
    if robustness:
        perturbations = robustness["perturbations"]
        short = {"dqn-one": r"$\times1$", "dqn-two": r"$\times2$", "fixed-two": "Fixed"}
        headers = ["Perturbation", *[f"Own {short[g]}" for g in robustness["groups"]],
                   *[f"W5 {short[g]}" for g in robustness["groups"]]]
        rows = []
        for perturbation in perturbations:
            rows.append([perturbation.replace("_", " "),
                         *[estimate(values[perturbation]["own"]["balanced_accuracy"], 1, 100)
                           for values in robustness["groups"].values()],
                         *[estimate(values[perturbation]["w5"]["balanced_accuracy"], 1, 100)
                           for values in robustness["groups"].values()]])
        table(destination, "robustness", headers, rows)
    dynamics = analysis.get("medical_dynamics")
    if dynamics:
        table(destination, "medical_dynamics", ["Generator", "Rounds", "Repeats 1-300", "Repeats last 500",
                                                 "BA 1-300", "BA last 500", "Top error last 500"], [
            [run, str(values["rounds"]), f"{values['near_repeat_rate_first_300']:.3f}",
             f"{values['near_repeat_rate_last_500']:.3f}", f"{100 * values['detector_accuracy_first_300']:.1f}",
             f"{100 * values['detector_accuracy_last_500']:.1f}",
             f"{values['top_error_rounds_last_500']}/{values['last_rounds']}"]
            for run, values in dynamics["runs"].items()])


def build_macros(metrics: dict, destination: Path) -> None:
    training = metrics["training"]["dqn-two"]
    first = training["first_1000"]["detector_accuracy"]["mean"]
    last = training["last_1000"]["detector_accuracy"]["mean"]
    test = metrics["fashion"]["test"]["quality"]
    initial_ffd = test["warm_start_w5/0/normal"]["ffd"]["mean"]
    last_ffd = test["dqn-two/6000/normal"]["ffd"]["mean"]
    medical = {key: r["auc"]["mean"] for key, r in metrics["medical"]["results"].items()}
    controls = metrics["ablations"]
    late = {group: metrics["training"][group]["last_1000"]["detector_accuracy"]["mean"]
            for group in ("dqn-two", "fixed-two")}
    final_ffd = [test[f"{group}/6000/normal"]["ffd"]["mean"] for group in GROUPS]
    macros = {
        # Numbers quoted by the conclusions and the lessons learned.
        "LateBaDqnTwo": f"{100 * late['dqn-two']:.1f}",
        "LateBaFixedTwo": f"{100 * late['fixed-two']:.1f}",
        "FfdWarmStart": f"{initial_ffd:.3f}",
        "FfdFinalMin": f"{min(final_ffd):.3f}",
        "FfdFinalMax": f"{max(final_ffd):.3f}",
        "FashionAbstract": (
            f"With two learned detectors, online balanced accuracy rose from {100 * first:.1f}\\% to "
            f"{100 * last:.1f}\\%. Later detectors rejected more outputs from early generators. Later generators "
            "recovered some acceptance against those fixed detectors. The evaluator favored inspecting "
            "the highest reconstruction errors, but its precision declined over training. "
            f"Fr\\'echet Fashion-MNIST distance rose from {initial_ffd:.2f} at initialization to {last_ffd:.2f} "
            "for the two-detector DQN at round 6,000."
        ),
        "MedicalAbstract": (
            f"The independent detector reached test ROC-AUC {medical['independent_realism_detector']:.3f}. "
            f"Pneumonia classifier AUC averaged {medical['real_only']:.4f} with real data, "
            f"{medical['real_and_synthetic']:.4f} with synthetics, and "
            f"{medical['real_and_resampled_real']:.4f} with matched resampling."
        ),
        "AblationInterpretation": (
            f"The classical detector's self AUC was {controls['classical-one']['auc']['mean']:.3f}, "
            f"compared with {controls['dqn-one']['auc']['mean']:.3f} for SmallCNN in the one-opponent "
            f"GAN game. Under the fixed corruption source, SmallCNN reached "
            f"{controls['corruption-one']['auc']['mean']:.3f}. The reserved critic assigned AUC "
            f"{controls['classical-one']['reserved_auc']['mean']:.3f} to generations learned "
            f"against the classical detector and {controls['corruption-one']['reserved_auc']['mean']:.3f} "
            "to the fixed transforms."
        ),
    }
    (destination / "macros.tex").write_text(
        "\n".join(r"\newcommand{\%s}{%s}" % (key, text) for key, text in macros.items()) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    metrics = read(args.metrics)
    args.destination.mkdir(parents=True, exist_ok=True)
    build_fashion_tables(metrics, args.destination)
    build_medical_tables(metrics, args.runs, args.destination)
    build_extended_tables(metrics, args.destination)
    build_game_tables(metrics, args.destination)
    build_macros(metrics, args.destination)


if __name__ == "__main__":
    main()
