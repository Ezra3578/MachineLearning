"""Run the integration check or train the adversarial agents on ROCm."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import torch
from torchvision.utils import save_image

from .environment.fashion import (
    CHECKPOINTS,
    SPLIT_SEED,
    SPLITS_PATH,
    FashionEnvironment,
    Observation,
    RoundActions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent


def fixed_actions(observation: Observation) -> RoundActions:
    """Alternate fixed decisions to exercise all action paths in a short run."""
    alternate = observation.round_index % 2 == 1
    return RoundActions(
        generator="clipped_normal" if alternate else "normal",
        discriminators={
            "vanilla": "current",
            "wgan_critic": "replay" if alternate and observation.has_replay else "current",
        },
        evaluator="highest_error" if alternate else "uniform",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--mode", choices=("smoke", "fixed", "dqn"), default="smoke")
    parser.add_argument("--dataset", choices=("fashion", "pneumonia"), default="fashion")
    parser.add_argument("--data-root", type=Path, help="folder containing the PneumoniaMNIST NPZ")
    parser.add_argument("--detector", choices=("neural", "classical"), default="neural")
    parser.add_argument("--detectors", type=int, choices=(1, 2), default=2)
    parser.add_argument("--generator", choices=("gan", "corruption"), default="gan")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("a working ROCm PyTorch GPU is required; use the Workshop 2 ROCm environment")
    if not 0 <= args.gpu_index < torch.cuda.device_count():
        parser.error("--gpu-index is outside the available ROCm devices")
    device = torch.device("cuda", args.gpu_index)
    if args.mode != "smoke":
        from .learning_run import run_training

        torch.cuda.get_device_properties(device)
        torch.cuda.reset_peak_memory_stats(device)
        run_training(args, REPO_ROOT, PROJECT_ROOT, device)
        return

    args.out_dir = args.out_dir or PROJECT_ROOT / "output/phase1"
    if args.out_dir.exists():
        parser.error(f"--out-dir already exists: {args.out_dir}; choose a new path")

    properties = torch.cuda.get_device_properties(device)
    print(f"[phase1] {properties.name} | {device} | HIP {torch.version.hip}", flush=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    env = FashionEnvironment.from_workshops(REPO_ROOT, device, args.batch_size)
    observation = env.reset(args.seed)
    torch.cuda.synchronize(device)
    setup_seconds = time.perf_counter() - started

    args.out_dir.mkdir(parents=True, exist_ok=False)
    rewards: dict[str, list[float]] = {}
    rollout_started = time.perf_counter()
    with (args.out_dir / "rounds.jsonl").open("w", encoding="utf-8") as log:
        for _ in range(args.rounds):
            actions = fixed_actions(observation)
            result = env.step(actions)
            observation = result.observation
            row = {
                "round": observation.round_index,
                "actions": asdict(actions),
                "rewards": result.rewards,
                "metrics": observation.previous_metrics,
                "real_indices": result.real_indices,
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            for role, reward in result.rewards.items():
                rewards.setdefault(role, []).append(reward)
    rollout_seconds = time.perf_counter() - rollout_started

    n_images = min(args.batch_size, 8)
    samples = torch.cat((result.real[:n_images], result.generated[:n_images]))
    save_image(samples, args.out_dir / "samples.png", nrow=n_images, normalize=True, value_range=(-1, 1))
    summary = {
        "phase": 1,
        "mode": "fixed_policy",
        "dataset": "Fashion-MNIST",
        "seed": args.seed,
        "split_seed": SPLIT_SEED,
        "splits_path": SPLITS_PATH,
        "probe_images": env.probe_indices.numel(),
        "rounds": args.rounds,
        "batch_size": args.batch_size,
        "checkpoints": CHECKPOINTS,
        "thresholds": env.thresholds,
        "mean_rewards": {role: fmean(values) for role, values in rewards.items()},
        "device": str(device),
        "gpu": properties.name,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "setup_seconds": round(setup_seconds, 4),
        "rollout_seconds": round(rollout_seconds, 4),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[phase1] {args.rounds} rounds complete -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
