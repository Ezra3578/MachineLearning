"""Neural and classical components used by the adversarial agents."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from Workshop_2.src.model import SmallCNN
from Workshop_4.src.autoencoder import ConvAE, load_autoencoder_checkpoint
from Workshop_5.src.gan import Discriminator, Generator, load_generator_checkpoint

from ..environment.config import CHECKPOINTS


class ClassicalDetector(nn.Module):
    """Logistic regression over hand-crafted intensity and edge features.

    With ``scaled=True`` the seven features are standardized with the mean and
    standard deviation of real training images. Those statistics are buffers, so
    they are saved in the checkpoint; call :meth:`fit_scaler` once before training.
    """

    def __init__(self, scaled: bool = False) -> None:
        super().__init__()
        self.scaled = scaled
        self.classifier = nn.Linear(7, 1)
        if scaled:  # the unscaled detector keeps the state dict of the reported runs
            self.register_buffer("feature_mean", torch.zeros(7))
            self.register_buffer("feature_std", torch.ones(7))

    @staticmethod
    def features(x: Tensor) -> Tensor:
        flat = x.flatten(1)
        return torch.stack((
            flat.mean(1), flat.std(1), (flat > 0).float().mean(1),
            x.diff(dim=2).abs().flatten(1).mean(1), x.diff(dim=3).abs().flatten(1).mean(1),
            x[:, :, 7:21, 7:21].flatten(1).mean(1), x[:, :, :4, :].flatten(1).mean(1),
        ), dim=1)

    @torch.no_grad()
    def fit_scaler(self, real_images: Tensor) -> None:
        """Estimate the standardization from real training images only."""
        if not self.scaled:
            raise ValueError("fit_scaler needs ClassicalDetector(scaled=True)")
        values = torch.cat([self.features(chunk) for chunk in real_images.split(4096)])
        self.feature_mean.copy_(values.mean(0))
        self.feature_std.copy_(values.std(0).clamp_min(1e-6))

    def forward(self, x: Tensor) -> Tensor:
        values = self.features(x)
        if self.scaled:
            values = (values - self.feature_mean) / self.feature_std
        return self.classifier(values).squeeze(1)


class ConvolutionalDetector(Discriminator):
    """W5 discriminator architecture with a binary logit for numerical stability."""

    def __init__(self) -> None:
        super().__init__()
        self.features[-1] = nn.Identity()


class MLPDetector(nn.Module):
    """Light fully connected detector: the flattened image has no spatial prior."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(28 * 28, 128), nn.LeakyReLU(0.2),
            nn.Dropout(0.3), nn.Linear(128, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x + self.body(x))


class ResidualDetector(nn.Module):
    """Small CNN with one residual block, global average pooling and a binary logit."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
            ResidualBlock(16), nn.MaxPool2d(2),                    # 28 -> 14
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),  # 14 -> 7
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(32, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(1)


DETECTOR_KINDS = ("neural", "classical", "classical-scaled")
# Neural detectors in the order they are added as --detectors grows (1, 2 or 4).
NEURAL_DETECTORS = {
    "smallcnn": lambda: SmallCNN(num_classes=1),
    "vanilla": ConvolutionalDetector,
    "mlp": MLPDetector,
    "residual": ResidualDetector,
}
CLASSICAL_DETECTORS = {"classical": ClassicalDetector, "classical_scaled": lambda: ClassicalDetector(scaled=True)}


def make_detectors(kind: str, count: int, device: torch.device) -> dict[str, nn.Module]:
    if kind not in DETECTOR_KINDS:
        raise ValueError(f"unknown detector kind {kind!r}; choose from {DETECTOR_KINDS}")
    layers = (
        {"classical": CLASSICAL_DETECTORS["classical"]} if kind == "classical"
        else {"classical_scaled": CLASSICAL_DETECTORS["classical_scaled"]} if kind == "classical-scaled"
        else NEURAL_DETECTORS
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
