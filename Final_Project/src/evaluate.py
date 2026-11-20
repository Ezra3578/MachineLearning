"""Evaluate held-out data and cross-play saved generators against saved detectors."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import Tensor
from torchvision.utils import save_image

from Workshop_2.src.data import FMNIST_MEAN, FMNIST_STD
from Workshop_2.src.model import SmallCNN
from Workshop_5.src.gan import Critic, Generator

from .agents.models import generate, make_detectors
from .environment.data import load_domain
from .environment.fashion import CHECKPOINTS
from .metrics import frechet
from .train import PROJECT_ROOT, REPO_ROOT


def select_gpu(index: int) -> torch.device:
    if not torch.version.hip or not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
        raise SystemExit("A working ROCm PyTorch GPU is required.")
    return torch.device("cuda", index)


def generator_from_checkpoint(state: dict, device: torch.device) -> Generator | None:
    cfg = state["config"]
    if cfg["generator"] == "corruption":
        return None
    model = Generator(num_classes=2 if cfg["dataset"] == "pneumonia" else 0).to(device)
    model.load_state_dict(state["models"]["generator"])
    return model.eval()


def model_scores(model: torch.nn.Module, images: Tensor) -> Tensor:
    return torch.cat([model(chunk).flatten() for chunk in images.split(128)])


def fashion_features(model: SmallCNN, images: Tensor) -> tuple[Tensor, Tensor]:
    features = torch.cat([
        model.gap(model.features(((chunk + 1) / 2 - FMNIST_MEAN) / FMNIST_STD)).flatten(1)
        for chunk in images.split(128)
    ])
    return features, model.classifier(features).argmax(1)


def strategy_counts(path: Path, limit: int) -> dict:
    counts: dict[str, Counter] = {}
    log = path.parent / "rounds.jsonl"
    if not log.exists():
        return counts
    with log.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["round"] > limit:
                break
            for role, action in row["actions"].items():
                counts.setdefault(role, Counter())[action] += 1
    return counts


@torch.inference_mode()
def evaluate(paths: list[Path], device: torch.device, split: str, examples: int,
             seed: int, data_root: Path | None, output: Path) -> None:
    states = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    dataset = states[0]["config"]["dataset"]
    if any(state["config"]["dataset"] != dataset for state in states):
        raise ValueError("checkpoints must share a dataset")
    names = [f"{path.parent.name}/{path.stem}" for path in paths]
    if len(set(names)) != len(names):
        raise ValueError("choose checkpoints with unique run and file names")

    saved_root = states[0]["config"]["data_root"]
    data = load_domain(REPO_ROOT, dataset, device, data_root or (Path(saved_root) if saved_root else None))
    source = getattr(data, split)
    rng = torch.Generator(device=device).manual_seed(seed)
    indices = torch.randperm(len(source), device=device, generator=rng)[:examples]
    real = source[indices]
    normal = torch.randn(len(real), 100, device=device, generator=rng)
    latents = {"normal": normal, "clipped": normal.clamp(-1, 1)}

    detectors = {}
    for name, state in zip(names, states):
        cfg = state["config"]
        for detector_name, model in make_detectors(cfg["detector"], cfg["detectors"], device).items():
            model.load_state_dict(state["models"][detector_name])
            detectors[f"{name}/{detector_name}"] = (model.eval(), 0.0)

    extractor = None
    if dataset == "fashion":
        extractor = SmallCNN().to(device).eval()
        pretrained = torch.load(REPO_ROOT / "Workshop_2/checkpoints/model_best.pt",
                                map_location="cpu", weights_only=False)
        extractor.load_state_dict(pretrained["state_dict"])
        real_features, _ = fashion_features(extractor, real.images)
        reference = Critic().to(device).eval()
        checkpoint = torch.load(REPO_ROOT / CHECKPOINTS["wgan_critic"], map_location="cpu", weights_only=False)
        reference.load_state_dict(checkpoint["critic_state_dict"])
        # Calibrate the reserved critic independently on W5 outputs and training images.
        train = data.train[:len(real)]
        wgan = Generator().to(device).eval()
        wgan.load_state_dict(checkpoint["generator_state_dict"])
        calibration_noise = torch.randn(len(train), 100, device=device, generator=rng)
        calibration_fake = torch.cat([wgan(chunk) for chunk in calibration_noise.split(128)])
        threshold = (model_scores(reference, train.images).mean()
                     + model_scores(reference, calibration_fake).mean()).div(2).item()
        detectors["reserved_w5_critic"] = (reference, threshold)

    real_rates = {
        key: (model_scores(model, real.images) >= cutoff).float().mean().item()
        for key, (model, cutoff) in detectors.items()
    }
    comparisons = []
    sample_rows = [real.images[:8]]
    for name, path, state in zip(names, paths, states):
        generator = generator_from_checkpoint(state, device)
        for action, latent in latents.items():
            fake = torch.cat([
                generate(generator, z, batch.labels, batch.images)
                for z, batch in zip(latent.split(128), (real[i:i+128] for i in range(0, len(real), 128)))
            ])
            fool = {key: (model_scores(model, fake) >= cutoff).float().mean().item()
                    for key, (model, cutoff) in detectors.items()}
            result = {
                "generator": name, "round": state["round"], "action": action, "fool_rate": fool,
                "balanced_accuracy": {key: (rate + 1 - fool[key]) / 2 for key, rate in real_rates.items()},
                "training_actions": strategy_counts(path, state["round"]),
            }
            if extractor is not None:
                features, labels = fashion_features(extractor, fake)
                result["ffd"] = frechet(real_features, features)
                result["predicted_class_counts"] = labels.bincount(minlength=data.classes).tolist()
                result["feature_spread"] = features.std(dim=0).mean().item()
            comparisons.append(result)
            if action == "normal":
                sample_rows.append(fake[:8])

    output.mkdir(parents=True, exist_ok=False)
    payload = {
        "dataset": dataset, "split": split, "seed": seed, "examples": len(real),
        "gpu": torch.cuda.get_device_name(device), "hip": torch.version.hip,
        "real_acceptance": real_rates, "cross_play": comparisons,
    }
    (output / "cross_play.json").write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    save_image(torch.cat(sample_rows), output / "samples.png", nrow=min(len(real), 8),
               normalize=True, value_range=(-1, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--examples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "output/cross-play")
    args = parser.parse_args()
    if args.examples < 2:
        parser.error("--examples must be at least 2")
    evaluate(args.checkpoints, select_gpu(args.gpu_index), args.split, args.examples,
             args.seed, args.data_root, args.out_dir)
    print(f"[evaluate] {args.out_dir / 'cross_play.json'}")


if __name__ == "__main__":
    main()
