"""Neural and classical components used by the adversarial agents."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from Workshop_2.src.model import SmallCNN
from Workshop_4.src.autoencoder import ConvAE, load_autoencoder_checkpoint
from Workshop_5.src.gan import Discriminator, Generator, load_generator_checkpoint

from ..environment.fashion import CHECKPOINTS


class ClassicalDetector(nn.Module):
    """Logistic regression over hand-crafted intensity and edge features."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(7, 1)

    def forward(self, x: Tensor) -> Tensor:
        flat = x.flatten(1)
        features = torch.stack((
            flat.mean(1), flat.std(1), (flat > 0).float().mean(1),
            x.diff(dim=2).abs().flatten(1).mean(1), x.diff(dim=3).abs().flatten(1).mean(1),
            x[:, :, 7:21, 7:21].flatten(1).mean(1), x[:, :, :4, :].flatten(1).mean(1),
        ), dim=1)
        return self.classifier(features).squeeze(1)


class ConvolutionalDetector(Discriminator):
    """W5 discriminator architecture with a binary logit for numerical stability."""

    def __init__(self) -> None:
        super().__init__()
        self.features[-1] = nn.Identity()


def make_detectors(kind: str, count: int, device: torch.device) -> dict[str, nn.Module]:
    layers = (
        {"classical": ClassicalDetector}
        if kind == "classical"
        else {"smallcnn": lambda: SmallCNN(num_classes=1), "vanilla": ConvolutionalDetector}
    )
    return {name: make().to(device) for name, make in list(layers.items())[:count]}


def load_models(repo: Path, dataset: str, kind: str, device: torch.device,
                *, warm_start: bool) -> tuple[Generator | None, ConvAE]:
    if dataset == "fashion" and warm_start:
        autoencoder, _ = load_autoencoder_checkpoint(str(repo / CHECKPOINTS["autoencoder"]))
    else:
        autoencoder = ConvAE(z_dim=64)
    if kind == "corruption":
        generator = None
    elif dataset == "fashion" and warm_start:
        generator, _ = load_generator_checkpoint(str(repo / CHECKPOINTS["vanilla"]))
    else:
        generator = Generator(num_classes=2 if dataset == "pneumonia" else 0)
    if generator is not None:
        generator.to(device)
    return generator, autoencoder.to(device)


def generate(model: Generator | None, latent: Tensor, labels: Tensor, reference: Tensor) -> Tensor:
    if model is None:
        return reference.roll(5, dims=-1).flip(-2)
    return model(latent, labels if model.num_classes else None)


def detector_loss(model: nn.Module, real: Tensor, fake: Tensor) -> Tensor:
    real_logits, fake_logits = model(torch.cat((real, fake))).flatten().split((len(real), len(fake)))
    return (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()) / 2
