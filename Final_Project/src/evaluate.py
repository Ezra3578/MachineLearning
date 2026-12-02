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
from Workshop_4.src.autoencoder import ConvAE
from Workshop_5.src.gan import Critic, Generator, load_generator_checkpoint

from .agents.models import generate, make_detectors
from .environment.data import load_domain
from .environment.config import CHECKPOINTS
from .metrics import frechet, roc
from .runtime import device_name, select_device
from .runtime import PROJECT_ROOT, REPO_ROOT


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


def audit_reconstruction(state: dict, images: Tensor, seed: int) -> dict[str, float]:
    model = ConvAE(z_dim=64).to(images.device).eval()
    model.load_state_dict(state["models"]["autoencoder"])
    rng = torch.Generator(device=images.device).manual_seed(seed)
    hits = count = 0
    expected_uniform_hits = 0.0
    for batch in images.split(32):
        budget = max(1, len(batch) // 4)
        mask = torch.zeros(len(batch), dtype=torch.bool, device=batch.device)
        mask[torch.randperm(len(batch), device=batch.device, generator=rng)[:budget]] = True
        candidates = (batch + 1) / 2
        candidates[mask, :, 7:21, 7:21] = 0
        reconstructed, _ = model(candidates)
        errors = (candidates - reconstructed).square().flatten(1).mean(1)
        hits += int(mask[errors.topk(budget).indices].sum())
        count += budget
        expected_uniform_hits += budget * budget / len(batch)
    return {"precision_highest_error": hits / count, "uniform_expected": expected_uniform_hits / count,
            "audited": count}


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

    real_scores = {key: model_scores(model, real.images) for key, (model, _) in detectors.items()}
    real_rates = {
        key: (real_scores[key] >= cutoff).float().mean().item()
        for key, (model, cutoff) in detectors.items()
    }
    score_target = torch.cat((torch.ones_like(real.labels), torch.zeros_like(real.labels)))
    comparisons = []
    sample_indices = torch.arange(min(len(real), 8), device=device)
    sample_rows = [real.images[sample_indices]]
    candidates = [(name, path, state) for name, path, state in zip(names, paths, states)]
    if extractor is not None:
        candidates.insert(0, ("warm_start_w5", None, None))
    sample_labels = ["real"]
    for name, path, state in candidates:
        if state is None:
            generator, _ = load_generator_checkpoint(str(REPO_ROOT / CHECKPOINTS["vanilla"]))
            generator = generator.to(device).eval()
        else:
            generator = generator_from_checkpoint(state, device)
        for action, latent in latents.items():
            fake = torch.cat([
                generate(generator, z, batch.labels, batch.images)
                for z, batch in zip(latent.split(128), (real[i:i+128] for i in range(0, len(real), 128)))
            ])
            fake_scores = {key: model_scores(model, fake) for key, (model, _) in detectors.items()}
            fool = {key: (fake_scores[key] >= cutoff).float().mean().item()
                    for key, (model, cutoff) in detectors.items()}
            auc = {}
            for key in detectors:
                fpr, tpr, _ = roc(score_target, torch.cat((real_scores[key], fake_scores[key])))
                auc[key] = torch.trapezoid(tpr, fpr).item()
            result = {
                "generator": name, "round": state["round"] if state else 0, "action": action, "fool_rate": fool,
                "balanced_accuracy": {key: (rate + 1 - fool[key]) / 2 for key, rate in real_rates.items()},
                "auc": auc,
                "training_actions": strategy_counts(path, state["round"]) if state else {},
            }
            if state is not None:
                result["reconstruction_audit"] = audit_reconstruction(state, fake, seed + 1)
            if extractor is not None:
                features, labels = fashion_features(extractor, fake)
                result["ffd"] = frechet(real_features, features)
                result["predicted_class_counts"] = labels.bincount(minlength=data.classes).tolist()
                result["feature_spread"] = features.std(dim=0).mean().item()
            comparisons.append(result)
            if action == "normal":
                sample_rows.append(fake[sample_indices])
                sample_labels.append(name)

    output.mkdir(parents=True, exist_ok=False)
    payload = {
        "dataset": dataset, "split": split, "seed": seed, "examples": len(real),
        "device": device_name(device), "hip": torch.version.hip,
        "real_acceptance": real_rates, "cross_play": comparisons, "sample_rows": sample_labels,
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
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "output/cross-play")
    args = parser.parse_args()
    if args.examples < 2:
        parser.error("--examples must be at least 2")
    evaluate(args.checkpoints, select_device(args.gpu_index, args.device), args.split, args.examples,
             args.seed, args.data_root, args.out_dir)
    print(f"[evaluate] {args.out_dir / 'cross_play.json'}")


if __name__ == "__main__":
    main()
