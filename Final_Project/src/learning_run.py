"""Train, checkpoint and resume the adversarial game."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from statistics import fmean

import torch
from torchvision.utils import save_image

from .environment.data import load_domain
from .environment.learning import Game
from .runtime import device_name


def save_checkpoint(game: Game, out_dir: Path) -> Path:
    path = out_dir / f"checkpoint_{game.round:08d}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(game.state_dict(), temporary)
    os.replace(temporary, path)
    return path


def recover_log(path: Path, step: int) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row["round"] <= step:
            rows.append(row)
    if [row["round"] for row in rows] != list(range(1, step + 1)):
        raise ValueError("the log does not contain every round through the checkpoint")
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    os.replace(temporary, path)
    return rows


def run_training(args, repo: Path, project: Path, device: torch.device) -> None:
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")
    state = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    out_dir = args.out_dir or (args.resume.parent if args.resume else project / "output/learning")
    if state is not None:
        if out_dir.resolve() != args.resume.parent.resolve():
            raise ValueError("resume in the original output directory")
        if any(path.name > args.resume.name for path in out_dir.glob("checkpoint_*.pt")):
            raise ValueError("resume from the latest checkpoint in the directory")
        if args.rounds <= state["round"]:
            raise ValueError("--rounds is the new total and must be greater than the saved round")
        config = state["config"]
        if args.mode != config["mode"]:
            raise ValueError(f"resume with --mode {config['mode']}")
    else:
        if out_dir.exists():
            raise ValueError(f"--out-dir already exists: {out_dir}")
        config = {
            "dataset": args.dataset, "mode": args.mode, "seed": args.seed,
            "batch_size": args.batch_size, "detector": args.detector,
            "detectors": args.detectors, "generator": args.generator,
            "data_root": str(args.data_root.resolve()) if args.data_root else None,
        }
        if args.detector == "classical" and args.detectors != 1:
            raise ValueError("the classical control uses --detectors 1")
        if args.batch_size < 4 or args.batch_size % args.detectors:
            raise ValueError("--batch-size must be at least 4 and divisible by --detectors")

    data_root = Path(config["data_root"]) if config["data_root"] else None
    data = load_domain(repo, config["dataset"], device, data_root)
    game = Game(data, config, repo, device, warm_start=state is None)
    if state is not None:
        game.load_state_dict(state)
        del state
        rows = recover_log(out_dir / "rounds.jsonl", game.round)
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
        rows = []

    n_images = min(config["batch_size"], 8)
    accelerator = device_name(device)
    print(f"[learn] {config['dataset']} | {config['mode']} | {accelerator} | HIP {torch.version.hip}", flush=True)
    started = time.perf_counter()
    with (out_dir / "rounds.jsonl").open("a", encoding="utf-8") as log:
        while game.round < args.rounds:
            round_start = time.perf_counter()
            row, images = game.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            row["seconds"] = round(time.perf_counter() - round_start, 6)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)
            if game.round % args.checkpoint_every == 0 or game.round == args.rounds:
                checkpoint = save_checkpoint(game, out_dir)
                save_image(images, out_dir / f"samples_{game.round:08d}.png",
                           nrow=n_images, normalize=True, value_range=(-1, 1))
                print(f"[learn] round {game.round}/{args.rounds} -> {checkpoint.name}", flush=True)

    summary = {
        "config": config, "rounds": game.round, "checkpoint": checkpoint.name,
        "device": str(device), "gpu": accelerator, "torch": torch.__version__, "hip": torch.version.hip,
        "elapsed_this_session_seconds": round(time.perf_counter() - started, 4),
        "seconds_per_round": fmean(row["seconds"] for row in rows),
        "mean_rewards": {name: fmean(row["rewards"][name] for row in rows) for name in game.action_names},
        "policy_updates": {name: policy.updates for name, policy in game.policies.items()},
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1)
        if device.type == "cuda" else None,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
