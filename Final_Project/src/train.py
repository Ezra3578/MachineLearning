"""Train the adversarial agents, or resume a run from a checkpoint.

A short check on CPU (12 rounds, then resume to 24) is described in the README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .agents.models import DETECTOR_KINDS
from .runtime import PROJECT_ROOT, REPO_ROOT, select_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=8, help="total rounds (the new total when resuming)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--mode", choices=("fixed", "dqn"), default="dqn",
                        help="alternating action schedule or Double DQN policies")
    parser.add_argument("--dataset", choices=("fashion", "pneumonia"), default="fashion")
    parser.add_argument("--data-root", type=Path, help="folder containing the PneumoniaMNIST NPZ")
    parser.add_argument("--detector", choices=DETECTOR_KINDS, default="neural",
                        help="neural networks, the logistic detector, or the logistic detector on standardized features")
    parser.add_argument("--detectors", type=int, choices=(1, 2, 4), default=2,
                        help="number of detectors; the batch size must be divisible by it")
    parser.add_argument("--generator", choices=("gan", "corruption"), default="gan")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")
    device = select_device(args.gpu_index, args.device)
    if device.type == "cuda":
        torch.cuda.get_device_properties(device)
        torch.cuda.reset_peak_memory_stats(device)

    from .learning_run import run_training

    run_training(args, REPO_ROOT, PROJECT_ROOT, device)


if __name__ == "__main__":
    main()
