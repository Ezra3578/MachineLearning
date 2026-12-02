"""Measure synthetic radiograph realism and downstream pneumonia classification."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torchvision.utils import save_image

from Workshop_6.src.transfer import SmallCNN

from .agents.models import ConvolutionalDetector, detector_loss
from .environment.data import Batch, load_domain
from .evaluate import generator_from_checkpoint, model_scores
from .metrics import clinical, roc
from .runtime import device_name, select_device
from .runtime import PROJECT_ROOT, REPO_ROOT


@torch.no_grad()
def synthesize(model, labels: Tensor, seed: int) -> Batch:
    rng = torch.Generator(device=labels.device).manual_seed(seed)
    samples = [
        model(torch.randn(len(chunk), model.z_dim, device=labels.device, generator=rng), chunk)
        for chunk in labels.split(128)
    ]
    return Batch(torch.cat(samples), labels)


def concatenate(first: Batch, second: Batch) -> Batch:
    return Batch(torch.cat((first.images, second.images)), torch.cat((first.labels, second.labels)))


def fit(model, real: Batch, fake: Batch | None, args, steps: int) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = torch.Generator(device=real.labels.device).manual_seed(args.seed)
    history = []
    for _ in range(args.epochs):
        losses = []
        for _ in range(steps):
            batch = real.sample(args.batch_size, rng)
            if fake is None:
                logits = model(batch.images).flatten()
                loss = F.binary_cross_entropy_with_logits(logits, batch.labels.float())
            else:
                loss = detector_loss(model, batch.images, fake.sample(args.batch_size, rng).images)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        history.append(torch.stack(losses).mean().item())
    return history


@torch.no_grad()
def scores_on(model, dataset: Batch) -> Tensor:
    return model_scores(model.eval(), dataset.images).sigmoid()


def matched_real_examples(real: Batch, labels: Tensor, seed: int) -> Batch:
    rng = torch.Generator(device=labels.device).manual_seed(seed)
    images = torch.empty((len(labels), *real.images.shape[1:]), device=labels.device)
    for label in (0, 1):
        mask = labels == label
        candidates = real.images[real.labels == label]
        indices = torch.randint(len(candidates), (int(mask.sum()),), device=labels.device, generator=rng)
        images[mask] = candidates[indices]
    return Batch(images, labels)


def paired_auc_intervals(labels: Tensor, scores: dict[str, Tensor], seed: int) -> dict:
    """Stratified bootstrap with the same sampled test images in every arm."""
    rng = np.random.default_rng(seed)
    labels = labels.cpu()
    groups = [torch.where(labels == label)[0].numpy() for label in (0, 1)]
    scores = {name: values.cpu() for name, values in scores.items()}
    comparisons = {
        "synthetic_minus_real_only": "real_only",
        "synthetic_minus_matched_real": "real_and_resampled_real",
    }
    deltas = {name: [] for name in comparisons}
    for _ in range(2000):
        idx = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        aucs = {}
        for arm, values in scores.items():
            fpr, tpr, _ = roc(labels[idx], values[idx])
            aucs[arm] = torch.trapezoid(tpr, fpr).item()
        for name, baseline in comparisons.items():
            deltas[name].append(aucs["real_and_synthetic"] - aucs[baseline])
    return {name: np.percentile(values, [2.5, 97.5]).tolist() for name, values in deltas.items()}


def evaluate_medical(args, device: torch.device) -> None:
    if args.out_dir.exists():
        raise ValueError(f"--out-dir already exists: {args.out_dir}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    if cfg["dataset"] != "pneumonia" or cfg["generator"] != "gan":
        raise ValueError("supply a trained PneumoniaMNIST GAN checkpoint")
    generator = generator_from_checkpoint(checkpoint, device)
    root = args.data_root or (Path(cfg["data_root"]) if cfg["data_root"] else None)
    data = load_domain(REPO_ROOT, "pneumonia", device, root)
    real = concatenate(data.train, data.probe)
    steps = args.steps_per_epoch or ceil(len(real) / args.batch_size)

    balanced_classes = torch.arange(args.generated_examples, device=device) % 2
    synthetic = synthesize(generator, balanced_classes, args.seed + 1)
    mixed = concatenate(real, synthetic)
    matched = concatenate(real, matched_real_examples(real, balanced_classes, args.seed + 5))
    outcomes, weights, test_predictions = {}, {}, {}
    for name, train in (
        ("real_only", real), ("real_and_synthetic", mixed), ("real_and_resampled_real", matched)
    ):
        torch.manual_seed(args.seed)
        classifier = SmallCNN(num_classes=1).to(device)
        history = fit(classifier, train, None, args, steps)
        val_scores = scores_on(classifier, data.val)
        test_scores = scores_on(classifier, data.test)
        result = clinical(data.test.labels, test_scores, data.val.labels, val_scores)
        result["loss_by_epoch"] = history
        if name == "real_only":
            predicted = scores_on(classifier, synthetic) >= result["validation_threshold"]
            result["synthetic_label_agreement_by_class"] = {
                str(label): (predicted[synthetic.labels == label] == bool(label)).float().mean().item()
                for label in (0, 1)
            }
        outcomes[name] = result
        test_predictions[name] = test_scores
        weights[name] = {key: value.cpu() for key, value in classifier.state_dict().items()}

    torch.manual_seed(args.seed)
    independent = ConvolutionalDetector().to(device)
    independent_synthetic = synthesize(generator, real.labels, args.seed + 2)
    history = fit(independent, real, independent_synthetic, args, steps)
    val_fake = synthesize(generator, data.val.labels, args.seed + 3)
    test_fake = synthesize(generator, data.test.labels, args.seed + 4)

    def realism_split(genuine: Batch, generated: Batch) -> tuple[Tensor, Tensor]:
        scores = torch.cat((scores_on(independent, genuine), scores_on(independent, generated)))
        target = torch.cat((torch.ones_like(genuine.labels), torch.zeros_like(generated.labels)))
        return target, scores

    outcomes["independent_realism_detector"] = clinical(
        *realism_split(data.test, test_fake), *realism_split(data.val, val_fake)
    )
    outcomes["independent_realism_detector"]["loss_by_epoch"] = history
    for label in (0, 1):
        genuine = test_fake.labels == label
        labels, scores = realism_split(data.test[genuine], test_fake[genuine])
        fpr, tpr, _ = roc(labels, scores)
        outcomes["independent_realism_detector"][f"class_{label}_auc"] = torch.trapezoid(tpr, fpr).item()
    weights["independent_realism_detector"] = {key: value.cpu() for key, value in independent.state_dict().items()}

    args.out_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "checkpoint": str(args.checkpoint), "device": device_name(device), "hip": torch.version.hip,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "steps_per_epoch": steps,
        "real_train": len(real), "synthetic_train": len(synthetic), "real_validation": len(data.val),
        "real_test": len(data.test), "results": outcomes,
        "paired_test_auc_difference_95ci": paired_auc_intervals(data.test.labels, test_predictions, args.seed),
    }
    (args.out_dir / "medical.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    torch.save(weights, args.out_dir / "downstream.pt")
    np.savez_compressed(args.out_dir / "test_scores.npz", labels=data.test.labels.cpu().numpy(),
                        **{name: score.cpu().numpy() for name, score in test_predictions.items()})
    example_idx = torch.cat([torch.where(data.test.labels == label)[0][:4] for label in (0, 1)])
    save_image(torch.cat((data.test.images[example_idx], test_fake.images[example_idx])), args.out_dir / "samples.png",
               nrow=8, normalize=True, value_range=(-1, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, help="short diagnostic budget; default uses real dataset size")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--generated-examples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "output/medical")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.generated_examples < 2:
        parser.error("use at least 1 epoch, a batch of 2 and 2 generated examples")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        parser.error("--steps-per-epoch must be positive")
    evaluate_medical(args, select_device(args.gpu_index, args.device))
    print(f"[medical] {args.out_dir / 'medical.json'}")


if __name__ == "__main__":
    main()
