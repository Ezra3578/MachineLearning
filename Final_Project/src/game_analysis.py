"""Game-theoretic and dynamic analysis of the saved runs. No training, no PyTorch.

Everything here reads files that already exist in ``results/runs``:

* the frozen cross-play of the nine main runs, for the empirical game, Nash
  equilibria, exploitability and the Pareto front;
* the Q-value probes of the policies (``analysis/q_values.json``);
* the 250-round windows of the medical game (``pneumonia*/rounds.jsonl``);
* the evaluation of every 1,000-round checkpoint (``quality-time-*``);
* the perturbation probes (``analysis/robustness.json``).

``summarize`` returns one dictionary that ``analyze.py`` stores in ``metrics.json``
under ``game_analysis``. Parts whose inputs are missing are left out.

The empirical game has three instants per condition (rounds 1,000, 3,000 and
6,000). Its equilibria are equilibria of that finite game and say nothing about
the equilibria of the complete game.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from .plotting import plt, subplots

SEEDS = (42, 43, 44)
GROUPS = ("dqn-one", "dqn-two", "fixed-two")
CHECKPOINTS = (1000, 3000, 6000)
STEPS = (1000, 2000, 3000, 4000, 5000, 6000)
LABELS = {"dqn-one": "DQN × 1", "dqn-two": "DQN × 2", "fixed-two": "Fixed × 2"}
COLORS = {"dqn-one": "#117a70", "dqn-two": "#244aa5", "fixed-two": "#9d4b1d"}
TOLERANCE = 1e-9


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_sd(values) -> dict:
    values = [float(v) for v in values]
    return {"mean": fmean(values), "sd": stdev(values) if len(values) > 1 else 0.0, "by_seed": values}


# ---------------------------------------------------------------------------
# Empirical game
# ---------------------------------------------------------------------------
def strategies() -> list[tuple[str, int]]:
    return [(group, step) for group in GROUPS for step in CHECKPOINTS]


def payoff_matrices(payload: dict, seed: int, players: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generator x detector-set matrices for one seed.

    A[i, j]  synthetic acceptance of generator i against the detectors of strategy j (generator payoff).
    B[i, j]  balanced accuracy of those detectors on the images of generator i (detector payoff).
    F[i]     Frechet Fashion-MNIST distance of generator i.
    """
    rows = {item["generator"]: item for item in payload["cross_play"] if item["action"] == "normal"}
    a = np.zeros((len(players), len(players)))
    b = np.zeros_like(a)
    f = np.zeros(len(players))
    for i, (group, step) in enumerate(players):
        row = rows[f"{group}-{seed}/checkpoint_{step:08d}"]
        f[i] = row["ffd"]
        for j, (det_group, det_step) in enumerate(players):
            prefix = f"{det_group}-{seed}/checkpoint_{det_step:08d}/"
            names = [name for name in row["fool_rate"] if name.startswith(prefix)]
            a[i, j] = fmean(row["fool_rate"][name] for name in names)
            b[i, j] = fmean(row["balanced_accuracy"][name] for name in names)
    return a, b, f


def regrets(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """How much each player could gain by deviating: row player with payoff a, column player with b."""
    return float((a @ y).max() - x @ a @ y), float((x @ b).max() - x @ b @ y)


def support_enumeration(a: np.ndarray, b: np.ndarray, max_support: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """All Nash equilibria of a nondegenerate bimatrix game with supports of equal size."""
    n, m = a.shape
    found: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, min(n, m, max_support or min(n, m)) + 1):
        for rows in itertools.combinations(range(n), k):
            for cols in itertools.combinations(range(m), k):
                # y on `cols` makes the rows of the support indifferent; x on `rows` does the same for the columns.
                system_y = np.zeros((k + 1, k + 1))
                system_y[:k, :k] = a[np.ix_(rows, cols)]
                system_y[:k, k] = -1
                system_y[k, :k] = 1
                system_x = np.zeros((k + 1, k + 1))
                system_x[:k, :k] = b[np.ix_(rows, cols)].T
                system_x[:k, k] = -1
                system_x[k, :k] = 1
                rhs = np.r_[np.zeros(k), 1.0]
                try:
                    y_sol, x_sol = np.linalg.solve(system_y, rhs), np.linalg.solve(system_x, rhs)
                except np.linalg.LinAlgError:
                    continue
                if (y_sol[:k] < -TOLERANCE).any() or (x_sol[:k] < -TOLERANCE).any():
                    continue
                x, y = np.zeros(n), np.zeros(m)
                x[list(rows)], y[list(cols)] = x_sol[:k], y_sol[:k]
                gain_row, gain_col = regrets(a, b, x, y)
                if gain_row <= 1e-7 and gain_col <= 1e-7:
                    found.append((x, y))
    return found


def describe(x: np.ndarray, y: np.ndarray, players: list[tuple[str, int]]) -> dict:
    def label(weights):
        return {f"{g}/{s}": round(float(w), 4) for (g, s), w in zip(players, weights) if w > 1e-6}
    return {"generator": label(x), "detector": label(y)}


def empirical_game(runs: Path, split: str = "test") -> dict | None:
    paths = [runs / f"fashion-{split}-{seed}" / "cross_play.json" for seed in SEEDS]
    if not all(path.is_file() for path in paths):
        return None
    payloads = [read(path) for path in paths]
    players = strategies()
    matrices = [payoff_matrices(payload, seed, players) for payload, seed in zip(payloads, SEEDS)]
    result: dict = {"split": split, "strategies": [f"{g}/{s}" for g, s in players], "within_condition": {}, "pooled": {}}

    # Three instants per condition: best responses, equilibria and the exploitability of the final pair.
    for group in GROUPS:
        idx = [i for i, (g, _) in enumerate(players) if g == group]
        per_seed = []
        for (a, b, _), seed in zip(matrices, SEEDS):
            sub_a, sub_b = a[np.ix_(idx, idx)], b[np.ix_(idx, idx)]
            equilibria = support_enumeration(sub_a, sub_b)
            final = np.eye(3)[-1]
            gain_gen, gain_det = regrets(sub_a, sub_b, final, final)
            pure = [(int(np.argmax(x)), int(np.argmax(y))) for x, y in equilibria if x.max() > 1 - 1e-9 and y.max() > 1 - 1e-9]
            per_seed.append({
                "seed": seed, "equilibria": len(equilibria),
                "pure_equilibria": [[CHECKPOINTS[i], CHECKPOINTS[j]] for i, j in pure],
                "final_pair_exploitability": gain_gen + gain_det,
                "generator_regret_final": gain_gen, "detector_regret_final": gain_det,
                "generator_best_response_to_detector": [CHECKPOINTS[int(k)] for k in sub_a.argmax(axis=0)],
                "detector_best_response_to_generator": [CHECKPOINTS[int(k)] for k in sub_b.argmax(axis=1)],
                "mixed": [describe(x, y, [(group, s) for s in CHECKPOINTS]) for x, y in equilibria
                          if not (x.max() > 1 - 1e-9 and y.max() > 1 - 1e-9)][:3],
            })
        result["within_condition"][group] = {
            "by_seed": per_seed,
            "mean_payoff_generator": np.mean([m[0][np.ix_(idx, idx)] for m in matrices], axis=0).tolist(),
            "mean_payoff_detector": np.mean([m[1][np.ix_(idx, idx)] for m in matrices], axis=0).tolist(),
            "final_pair_exploitability": mean_sd(item["final_pair_exploitability"] for item in per_seed),
        }

    # Nine strategies per side: every condition and instant against every other.
    pooled_seeds = []
    for (a, b, _), seed in zip(matrices, SEEDS):
        equilibria = support_enumeration(a, b)
        finals = [players.index((group, 6000)) for group in GROUPS]
        exploit = {}
        for group, index in zip(GROUPS, finals):
            unit = np.eye(len(players))[index]
            exploit[group] = sum(regrets(a, b, unit, unit))
        pooled_seeds.append({
            "seed": seed, "equilibria": len(equilibria),
            "equilibrium_support_sizes": sorted({int((x > 1e-6).sum()) for x, _ in equilibria}),
            "final_pair_exploitability": exploit,
            "examples": [describe(x, y, players) for x, y in equilibria[:3]],
        })
    result["pooled"] = {
        "by_seed": pooled_seeds,
        "mean_payoff_generator": np.mean([m[0] for m in matrices], axis=0).tolist(),
        "mean_payoff_detector": np.mean([m[1] for m in matrices], axis=0).tolist(),
        "final_pair_exploitability": {
            group: mean_sd(item["final_pair_exploitability"][group] for item in pooled_seeds) for group in GROUPS},
    }

    # Pareto front over (condition, instant): acceptance and detector accuracy up, Frechet distance down.
    points = []
    for i, (group, step) in enumerate(players):
        points.append({
            "strategy": f"{group}/{step}", "group": group, "step": step,
            "fool_rate": float(np.mean([m[0][i, i] for m in matrices])),
            "balanced_accuracy": float(np.mean([m[1][i, i] for m in matrices])),
            "ffd": float(np.mean([m[2][i] for m in matrices])),
        })
    for point in points:
        point["dominated_by"] = [
            other["strategy"] for other in points if other is not point
            and other["fool_rate"] >= point["fool_rate"] and other["balanced_accuracy"] >= point["balanced_accuracy"]
            and other["ffd"] <= point["ffd"]
            and (other["fool_rate"], other["balanced_accuracy"], -other["ffd"])
            != (point["fool_rate"], point["balanced_accuracy"], -point["ffd"])
        ]
        point["pareto"] = not point["dominated_by"]
    result["pareto"] = points
    return result


def plot_empirical_game(game: dict, destination: Path) -> None:
    fig, axes = subplots(1, 3, figsize=(9.6, 3.4), layout="constrained")
    matrix = np.array(game["pooled"]["mean_payoff_generator"])
    image = axes[0].imshow(matrix, cmap="cividis", vmin=0, vmax=1)
    labels = [f"{LABELS[s.split('/')[0]].replace(' × ', '×')[:6]} {int(s.split('/')[1]) // 1000}k"
              for s in game["strategies"]]
    axes[0].set_xticks(range(len(labels)), labels, rotation=70, ha="right", fontsize=6)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=6)
    axes[0].set_xlabel("Detectors of")
    axes[0].set_ylabel("Generator of")
    axes[0].set_title("Acceptance, 3 seeds", fontsize=9, loc="left")
    fig.colorbar(image, ax=axes[0], shrink=.7)
    for group in GROUPS:
        points = [p for p in game["pareto"] if p["group"] == group]
        axes[1].plot([p["ffd"] for p in points], [p["fool_rate"] for p in points], "-", color=COLORS[group], lw=1)
        axes[2].plot([p["ffd"] for p in points], [p["balanced_accuracy"] for p in points], "-", color=COLORS[group], lw=1,
                     label=LABELS[group])
    for point in game["pareto"]:
        for ax, key in ((axes[1], "fool_rate"), (axes[2], "balanced_accuracy")):
            ax.plot(point["ffd"], point[key], "o" if point["pareto"] else "x", color=COLORS[point["group"]],
                    ms=5 if point["pareto"] else 4)
            ax.annotate(f"{point['step'] // 1000}k", (point["ffd"], point[key]), fontsize=6,
                        xytext=(2, 2), textcoords="offset points")
    for ax, ylabel in ((axes[1], "Acceptance"), (axes[2], "Detector BA")):
        ax.set_xlabel("Fréchet distance")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
    axes[1].set_title("Pareto (o) and dominated (x)", fontsize=9, loc="left")
    axes[2].set_title("Lower distance is better", fontsize=9, loc="left")
    axes[2].legend(frameon=False, fontsize=7)
    fig.savefig(destination)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Strategy evolution (Q-values)
# ---------------------------------------------------------------------------
def strategy_summary(runs: Path) -> dict | None:
    path = runs / "analysis" / "q_values.json"
    if not path.is_file():
        return None
    data = read(path)
    groups = {}
    for group, roles in data["groups"].items():
        groups[group] = {
            role: {step: {"q_difference": mean_sd(values["mean"]), "greedy_second_share": mean_sd(values["greedy_second"])}
                   for step, values in steps.items()}
            for role, steps in roles.items()
        }
    agreement = {group: {role: mean_sd(pairs.values()) for role, pairs in roles.items()}
                 for group, roles in data["agreement"].items()}
    return {"states_per_run": data["states_per_run"], "action_pairs": data["action_pairs"],
            "groups": groups, "seed_agreement": agreement}


def plot_strategy(strategy: dict, destination: Path) -> None:
    roles = ("generator", "smallcnn", "vanilla", "evaluator")
    titles = {"generator": "Generator: clipped − normal", "smallcnn": "SmallCNN: replay − current",
              "vanilla": "Strided detector: replay − current", "evaluator": "Evaluator: top error − uniform"}
    fig, axes = subplots(2, 2, figsize=(9.2, 5.6), sharex=True, layout="constrained")
    for ax, role in zip(axes.flat, roles):
        for group, steps_by_role in strategy["groups"].items():
            if role not in steps_by_role:
                continue
            steps = sorted(steps_by_role[role], key=int)
            mean = np.array([steps_by_role[role][s]["q_difference"]["mean"] for s in steps])
            sd = np.array([steps_by_role[role][s]["q_difference"]["sd"] for s in steps])
            ax.plot([int(s) for s in steps], mean, marker="o", color=COLORS[group], label=LABELS[group], ms=3)
            ax.fill_between([int(s) for s in steps], mean - sd, mean + sd, color=COLORS[group], alpha=.12)
        ax.axhline(0, color="#555555", lw=.8, ls=":")
        ax.set_title(titles[role], fontsize=9, loc="left")
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Checkpoint round")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.savefig(destination)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Quality over time (every 1,000-round checkpoint of the nine main runs)
# ---------------------------------------------------------------------------
def quality_time_summary(runs: Path) -> dict | None:
    folders = {(group, seed): runs / f"quality-time-{group}-{seed}" / "cross_play.json"
               for group in GROUPS for seed in SEEDS}
    if not all(path.is_file() for path in folders.values()):
        return None
    result: dict = {"steps": list(STEPS), "groups": {}}
    for group in GROUPS:
        per_measure: dict[str, dict[int, list[float]]] = {}
        worst_step = []
        for seed in SEEDS:
            payload = read(folders[(group, seed)])
            rows = {item["generator"]: item for item in payload["cross_play"] if item["action"] == "normal"}
            ffd_by_step = {}
            for step in STEPS:
                row = rows[f"{group}-{seed}/checkpoint_{step:08d}"]
                counts = np.array(row["predicted_class_counts"], dtype=float)
                share = counts[counts > 0] / counts.sum()
                own = [name for name in row["fool_rate"] if name.startswith(f"{group}-{seed}/checkpoint_{step:08d}/")]
                values = {
                    "ffd": row["ffd"], "feature_spread": row["feature_spread"],
                    "normalized_class_entropy": float(-(share * np.log(share)).sum() / np.log(10)),
                    "own_acceptance": fmean(row["fool_rate"][n] for n in own),
                    "own_balanced_accuracy": fmean(row["balanced_accuracy"][n] for n in own),
                    "w5_acceptance": row["fool_rate"]["reserved_w5_critic"],
                    "w5_auc": row["auc"]["reserved_w5_critic"],
                    "audit_precision": row["reconstruction_audit"]["precision_highest_error"],
                }
                ffd_by_step[step] = values["ffd"]
                for key, value in values.items():
                    per_measure.setdefault(key, {}).setdefault(step, []).append(value)
            worst_step.append(max(ffd_by_step, key=ffd_by_step.get))
        result["groups"][group] = {
            "measures": {key: {str(step): mean_sd(values) for step, values in by_step.items()}
                         for key, by_step in per_measure.items()},
            "round_of_highest_ffd_by_seed": worst_step,
        }
    return result


def plot_quality_time(quality: dict, destination: Path) -> None:
    panels = (("ffd", "Fréchet distance"), ("normalized_class_entropy", "Class entropy"),
              ("own_acceptance", "Acceptance by own detectors"), ("w5_acceptance", "Acceptance by W5 critic"),
              ("w5_auc", "W5 critic AUC"), ("audit_precision", "Audit precision (top error)"))
    fig, axes = subplots(2, 3, figsize=(9.6, 5.2), sharex=True, layout="constrained")
    for ax, (key, title) in zip(axes.flat, panels):
        for group, values in quality["groups"].items():
            steps = quality["steps"]
            mean = np.array([values["measures"][key][str(s)]["mean"] for s in steps])
            sd = np.array([values["measures"][key][str(s)]["sd"] for s in steps])
            ax.plot(steps, mean, marker="o", ms=3, color=COLORS[group], label=LABELS[group])
            ax.fill_between(steps, mean - sd, mean + sd, color=COLORS[group], alpha=.12)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Checkpoint round")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.savefig(destination)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Medical game dynamics
# ---------------------------------------------------------------------------
def medical_runs(runs: Path) -> dict[str, Path]:
    found = {"42": runs / "pneumonia"}
    for seed in (43, 44):
        if (runs / f"pneumonia-{seed}" / "rounds.jsonl").is_file():
            found[str(seed)] = runs / f"pneumonia-{seed}"
    return {key: path for key, path in found.items() if (path / "rounds.jsonl").is_file()}


def medical_dynamics(runs: Path, window: int = 250) -> dict | None:
    folders = medical_runs(runs)
    if not folders:
        return None
    result: dict = {"window": window, "runs": {}}
    for key, folder in folders.items():
        rows = [json.loads(line) for line in (folder / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
        curves = []
        for start in range(0, len(rows) - window + 1, window):
            chunk = rows[start:start + window]
            entry = {"end": start + window,
                     **{name: fmean(r["metrics"][name] for r in chunk)
                        for name in ("fool_rate", "detector_accuracy", "near_repeat_rate", "detector_disagreement")}}
            for role in chunk[0]["actions"]:
                counts = Counter(r["actions"][role] for r in chunk)
                second = {"generator": "clipped", "evaluator": "highest_error"}.get(role, "replay")
                entry[f"action_{role}"] = counts[second] / len(chunk)
            entry["audit_precision"] = fmean(r["rewards"]["evaluator"] for r in chunk)
            curves.append(entry)
        first, last = rows[:300], rows[-500:]
        top_error = sum(r["actions"]["evaluator"] == "highest_error" for r in last)
        result["runs"][key] = {
            "rounds": len(rows), "curves": curves,
            "near_repeat_rate_first_300": fmean(r["metrics"]["near_repeat_rate"] for r in first),
            "near_repeat_rate_last_500": fmean(r["metrics"]["near_repeat_rate"] for r in last),
            "fool_rate_first_300": fmean(r["metrics"]["fool_rate"] for r in first),
            "detector_accuracy_first_300": fmean(r["metrics"]["detector_accuracy"] for r in first),
            "detector_accuracy_last_500": fmean(r["metrics"]["detector_accuracy"] for r in last),
            "top_error_rounds_last_500": top_error, "last_rounds": len(last),
        }
    return result


def plot_medical_dynamics(dynamics: dict, destination: Path) -> None:
    keys = ("fool_rate", "detector_accuracy", "near_repeat_rate", "audit_precision")
    titles = ("Synthetic acceptance", "Detector balanced accuracy", "Near-repeat rate", "Audit precision")
    fig, axes = subplots(2, 3, figsize=(9.6, 5.2), sharex=True, layout="constrained")
    for ax, key, title in zip(axes.flat, keys, titles):
        for run, values in dynamics["runs"].items():
            ax.plot([c["end"] for c in values["curves"]], [c[key] for c in values["curves"]], marker="o", ms=3,
                    label=f"generator {run}")
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(alpha=.2)
    action_ax = axes.flat[4]
    roles = [r for r in next(iter(dynamics["runs"].values()))["curves"][0] if r.startswith("action_")]
    first = next(iter(dynamics["runs"].values()))
    for role in roles:
        action_ax.plot([c["end"] for c in first["curves"]], [c[role] for c in first["curves"]], marker="o", ms=3,
                       label=role.replace("action_", ""))
    action_ax.set_title("Action shares (second action), first run", fontsize=9, loc="left")
    action_ax.legend(frameon=False, fontsize=6)
    action_ax.grid(alpha=.2)
    axes.flat[5].axis("off")
    axes[0, 0].legend(frameon=False, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    fig.savefig(destination)
    plt.close(fig)


def plot_medical_checkpoints(runs: Path, destination: Path) -> bool:
    folder = runs / "pneumonia"
    images = sorted(folder.glob("samples_*.png"))
    if not images:
        return False
    fig, axes = subplots(len(images) + 1, 1, figsize=(5.4, 0.62 * (len(images) + 1)), layout="constrained")
    first = plt.imread(images[0])
    axes[0].imshow(first[2:30, 2:-2], interpolation="nearest")  # real images of the first saved batch
    axes[0].set_ylabel("Real", rotation=0, ha="right", va="center", fontsize=7)
    for ax, path in zip(axes[1:], images):
        grid = plt.imread(path)
        ax.imshow(grid[32:60, 2:-2], interpolation="nearest")
        ax.set_ylabel(f"Round {int(path.stem.split('_')[-1])}", rotation=0, ha="right", va="center", fontsize=7)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(destination)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------
def robustness_summary(runs: Path) -> dict | None:
    path = runs / "analysis" / "robustness.json"
    if not path.is_file():
        return None
    data = read(path)
    summary: dict = {"examples": data["examples"], "perturbations": data["perturbations"], "groups": {}}
    for group, by_seed in data["groups"].items():
        summary["groups"][group] = {}
        for perturbation in data["perturbations"]:
            own, critic = [], []
            for entry in by_seed.values():
                detectors = entry[perturbation]
                own.append({k: fmean(v[k] for name, v in detectors.items() if name != "reserved_w5_critic")
                            for k in ("balanced_accuracy", "auc", "fool_rate", "real_acceptance")})
                critic.append(detectors["reserved_w5_critic"])
            summary["groups"][group][perturbation] = {
                "own": {k: mean_sd(o[k] for o in own) for k in own[0]},
                "w5": {k: mean_sd(c[k] for c in critic) for k in ("balanced_accuracy", "auc", "fool_rate", "real_acceptance")},
            }
    return summary


def plot_robustness(robustness: dict, destination: Path) -> None:
    perturbations = robustness["perturbations"]
    fig, axes = subplots(1, 2, figsize=(9.2, 3.4), sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, (("own", "Own detectors (round 6,000)"), ("w5", "Reserved W5 critic"))):
        for group, values in robustness["groups"].items():
            ax.errorbar(range(len(perturbations)), [values[p][key]["balanced_accuracy"]["mean"] for p in perturbations],
                        [values[p][key]["balanced_accuracy"]["sd"] for p in perturbations],
                        marker="o", ms=3, capsize=2, color=COLORS[group], label=LABELS[group])
        ax.axhline(.5, color="#555555", ls=":", lw=.8)
        ax.set_xticks(range(len(perturbations)), [p.replace("_", " ") for p in perturbations], rotation=35, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(destination)
    plt.close(fig)


# ---------------------------------------------------------------------------
def summarize(runs: Path) -> dict:
    parts = {
        "empirical_game": empirical_game(runs),
        "strategy": strategy_summary(runs),
        "quality_time": quality_time_summary(runs),
        "medical_dynamics": medical_dynamics(runs),
        "robustness": robustness_summary(runs),
    }
    return {key: value for key, value in parts.items() if value is not None}


def plot_all(analysis: dict, runs: Path, destination: Path) -> None:
    if "empirical_game" in analysis:
        plot_empirical_game(analysis["empirical_game"], destination / "empirical_game.pdf")
    if "strategy" in analysis:
        plot_strategy(analysis["strategy"], destination / "strategy.pdf")
    if "quality_time" in analysis:
        plot_quality_time(analysis["quality_time"], destination / "quality_time.pdf")
    if "medical_dynamics" in analysis:
        plot_medical_dynamics(analysis["medical_dynamics"], destination / "medical_dynamics.pdf")
        plot_medical_checkpoints(runs, destination / "medical_checkpoints.pdf")
    if "robustness" in analysis:
        plot_robustness(analysis["robustness"], destination / "robustness.pdf")
