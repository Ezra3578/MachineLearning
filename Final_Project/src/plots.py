"""Debugging plots of one cross-play file and of raw round logs (PNG).

The report does not use this module. Its figures come from analyze.py and
game_analysis.py, which aggregate the nine runs and the three seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt


def plot_cross_play(data: dict, output: Path) -> None:
    def label(name: str) -> str:
        return name.replace("/checkpoint_", "\nr").replace("_w5_", " W5 ")

    names = list(data["real_acceptance"])
    rows = data["cross_play"]
    scores = [[row["fool_rate"][name] for name in names] for row in rows]
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.25), max(5, len(rows) * 0.55)))
    rendered = ax.imshow(scores, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(names)), [label(name) for name in names], rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), [f"{label(row['generator'])} · {row['action']}" for row in rows])
    ax.set_xlabel("Detector")
    ax.set_ylabel("Generator and sampling")
    fig.colorbar(rendered, ax=ax, label="Fool rate")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_learning(runs: list[Path], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for run in runs:
        with (run / "rounds.jsonl").open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
        rounds = [row["round"] for row in rows]
        for ax, (section, key, title) in zip(axes.flat, (
            ("metrics", "fool_rate", "Generator fool rate"),
            ("metrics", "detector_accuracy", "Detector balanced accuracy"),
            ("rewards", "evaluator", "Audit precision"),
            ("metrics", "near_repeat_rate", "Near-repeat rate"),
        )):
            ax.plot(rounds, [row[section][key] for row in rows], label=run.name, alpha=0.8, lw=1)
            ax.set_title(title)
            ax.set_ylim(-0.025, 1.025)
            ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cross_play", type=Path, help="cross_play.json")
    parser.add_argument("--runs", nargs="+", type=Path, help="training output directories")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    output = args.out_dir or args.cross_play.parent
    output.mkdir(parents=True, exist_ok=True)
    payload = json.loads(args.cross_play.read_text(encoding="utf-8"))
    plot_cross_play(payload, output / "cross_play.png")
    if args.runs:
        plot_learning(args.runs, output / "learning_curves.png")
    print(f"[plots] {output}")


if __name__ == "__main__":
    main()
