"""Workshop 1 baseline: classical classifiers that separate real from generated images.

Each saved generator (and the Workshop 5 starting generator) is judged outside the
game by scikit-learn models trained on real training images against images that
generator produces. Two feature sets are used: the seven image statistics of the
classical detector, and PCA components of the pixels. Validation and test use the
same real indices and the same latent draws for every generator, so the numbers
are comparable with the offline cross-play of ``evaluate.py``.

Only the Fashion-MNIST training partition is used to fit the models. Validation
and test never update anything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor

from Workshop_5.src.gan import load_generator_checkpoint

from .agents.models import ClassicalDetector, generate
from .environment.config import CHECKPOINTS
from .environment.data import load_domain
from .evaluate import generator_from_checkpoint
from .runtime import REPO_ROOT, select_device

FEATURE_SETS = ("image_features", "pixels_pca")
CLASSIFIERS = ("logistic", "random_forest", "hist_gradient_boosting")
PCA_COMPONENTS = 50


def make_classifier(name: str, seed: int):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    return HistGradientBoostingClassifier(random_state=seed)


def image_features(images: Tensor) -> np.ndarray:
    """The seven statistics of the classical detector, computed on [-1, 1] images."""
    return torch.cat([ClassicalDetector.features(chunk) for chunk in images.split(4096)]).cpu().numpy()


def pixel_features(images: Tensor) -> np.ndarray:
    return images.flatten(1).cpu().numpy()


def synthesize(generator, latent: Tensor, reference: Tensor, labels: Tensor) -> Tensor:
    with torch.inference_mode():
        return torch.cat([
            generate(generator, z, y, x)
            for z, y, x in zip(latent.split(512), labels.split(512), reference.split(512))
        ])


def evaluate_generator(generator, sets: dict, seed: int) -> dict:
    """Fit every classifier on the training pair and score validation and test."""
    fake = {name: synthesize(generator, batch["latent"], batch["real"].images, batch["real"].labels)
            for name, batch in sets.items()}
    result: dict[str, dict] = {}
    for feature_set in FEATURE_SETS:
        extract = image_features if feature_set == "image_features" else pixel_features
        matrices = {
            name: (extract(sets[name]["real"].images), extract(fake[name])) for name in sets
        }
        reducer = None
        if feature_set == "pixels_pca":  # fitted on the training pair only
            reducer = PCA(n_components=PCA_COMPONENTS, random_state=seed).fit(np.concatenate(matrices["train"]))
        def prepare(array):
            return reducer.transform(array) if reducer is not None else array
        x_train = prepare(np.concatenate(matrices["train"]))
        y_train = np.r_[np.ones(len(matrices["train"][0])), np.zeros(len(matrices["train"][1]))]
        result[feature_set] = {}
        for name in CLASSIFIERS:
            model = make_classifier(name, seed).fit(x_train, y_train)
            scores = {}
            for split in ("val", "test"):
                real_x, fake_x = (prepare(array) for array in matrices[split])
                x = np.concatenate((real_x, fake_x))
                y = np.r_[np.ones(len(real_x)), np.zeros(len(fake_x))]
                scores[split] = {
                    "auc": float(roc_auc_score(y, model.predict_proba(x)[:, 1])),
                    "balanced_accuracy": float(balanced_accuracy_score(y, model.predict(x))),
                }
            result[feature_set][name] = scores
    return result


def run(checkpoints: list[Path], out_dir: Path, examples: int, train_examples: int, seed: int,
        warm_start: bool, device: torch.device) -> dict:
    data = load_domain(REPO_ROOT, "fashion", device, None)
    rng = torch.Generator(device=device).manual_seed(seed)
    sets = {}
    for name, source, count in (("train", data.train, train_examples), ("val", data.val, examples),
                                ("test", data.test, examples)):
        indices = torch.randperm(len(source), device=device, generator=rng)[:count]
        sets[name] = {"real": source[indices],
                      "latent": torch.randn(count, 100, device=device, generator=rng)}
    payload = {"seed": seed, "train_examples": train_examples, "examples": examples,
               "pca_components": PCA_COMPONENTS, "generators": {}}
    if warm_start:
        generator, _ = load_generator_checkpoint(str(REPO_ROOT / CHECKPOINTS["vanilla"]))
        payload["generators"]["warm_start_w5"] = evaluate_generator(generator.to(device).eval(), sets, seed)
    for path in checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=False)
        generator = generator_from_checkpoint(state, device)
        if generator is None:
            continue  # the no-GAN control has no generator
        payload["generators"][f"{path.parent.name}/{path.stem}"] = evaluate_generator(generator, sets, seed)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "baseline_w1.json").write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path, help="game checkpoints (.pt) to judge")
    parser.add_argument("--warm-start", action="store_true", help="also judge the Workshop 5 starting generator")
    parser.add_argument("--examples", type=int, default=1024, help="real images per evaluation split")
    parser.add_argument("--train-examples", type=int, default=4096, help="real and fake images used to fit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cpu")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoints and not args.warm_start:
        parser.error("give at least one checkpoint or --warm-start")
    run(args.checkpoints, args.out_dir, args.examples, args.train_examples, args.seed,
        args.warm_start, select_device(args.gpu_index, args.device))
    print(f"[baseline_w1] {args.out_dir / 'baseline_w1.json'}")


if __name__ == "__main__":
    main()
