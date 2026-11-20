"""Fashion-MNIST rounds for the fixed-policy integration run."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from Workshop_2.src.data import load_fashion_mnist
from Workshop_4.src.autoencoder import ConvAE, load_autoencoder_checkpoint
from Workshop_5.src.gan import Critic, Discriminator, Generator, load_generator_checkpoint

SPLIT_SEED = 42
DETECTOR_NAMES = ("vanilla", "wgan_critic")
CHECKPOINTS = {
    "vanilla": "Workshop_5/checkpoints/gan_vanilla_best.pt",
    "wgan_critic": "Workshop_5/checkpoints/gan_wgan_best.pt",
    "autoencoder": "Workshop_4/checkpoints/ae_z64_best.pt",
}
SPLITS_PATH = "Workshop_2/data/splits.json"

GeneratorAction = Literal["normal", "clipped_normal"]
DetectorAction = Literal["current", "replay"]
EvaluatorAction = Literal["uniform", "highest_error"]


@dataclass(frozen=True)
class RoundActions:
    generator: GeneratorAction
    discriminators: dict[str, DetectorAction]
    evaluator: EvaluatorAction


@dataclass(frozen=True)
class Observation:
    round_index: int = 0
    has_replay: bool = False
    previous_metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RoundResult:
    observation: Observation
    rewards: dict[str, float]
    real_indices: list[int]
    real: Tensor
    generated: Tensor


class FashionEnvironment:
    """Run a round with frozen agents and an independent training probe split."""

    @classmethod
    @torch.inference_mode()
    def from_workshops(cls, repo: Path, device: torch.device, batch_size: int) -> FashionEnvironment:
        data_root = repo / "Workshop_2/data"
        raw, _ = load_fashion_mnist(data_root, repo / "Workshop_1/data/raw")
        indices = json.loads((repo / SPLITS_PATH).read_text(encoding="utf-8"))["indices"]["train"]
        train_indices = torch.tensor(indices, dtype=torch.long, device=device)
        split_rng = torch.Generator(device=device).manual_seed(SPLIT_SEED)
        order = torch.randperm(len(indices), device=device, generator=split_rng)
        probe_size = len(indices) // 10
        if not 2 <= batch_size <= probe_size:
            raise ValueError(f"batch size must be between 2 and {probe_size}")
        probe_indices = train_indices[order[:probe_size]]
        calibration_indices = train_indices[order[probe_size : probe_size + batch_size]]
        images = torch.from_numpy(raw).to(device).unsqueeze(1)

        generator, vanilla = load_generator_checkpoint(str(repo / CHECKPOINTS["vanilla"]))
        discriminator = Discriminator()
        discriminator.load_state_dict(vanilla["discriminator_state_dict"])
        critic, critic_checkpoint = Critic(), torch.load(
            repo / CHECKPOINTS["wgan_critic"], map_location="cpu", weights_only=False
        )
        critic.load_state_dict(critic_checkpoint["critic_state_dict"])
        autoencoder, _ = load_autoencoder_checkpoint(str(repo / CHECKPOINTS["autoencoder"]))
        return cls(
            images[probe_indices], probe_indices, images[calibration_indices],
            generator.to(device), discriminator.to(device), critic.to(device),
            autoencoder.to(device), batch_size, split_rng,
        )

    def __init__(
        self,
        probe_images: Tensor,
        probe_indices: Tensor,
        calibration_images: Tensor,
        generator: Generator,
        discriminator: Discriminator,
        critic: Critic,
        autoencoder: ConvAE,
        batch_size: int,
        calibration_rng: torch.Generator,
    ) -> None:
        self.probe_images = probe_images
        self.probe_indices = probe_indices
        self.device = probe_images.device
        self.batch_size = batch_size
        self.generator = generator.eval()
        self.detectors = {"vanilla": discriminator.eval(), "wgan_critic": critic.eval()}
        self.autoencoder = autoencoder.eval()
        self.data_rng = torch.Generator(device=self.device)
        self.latent_rng = torch.Generator(device=self.device)
        self.audit_rng = torch.Generator(device=self.device)

        # A WGAN critic's score is unbounded. Calibrate its cutoff on training
        # images outside the round probe. The vanilla output is a probability.
        with torch.inference_mode():
            latent = torch.randn(batch_size, generator.z_dim, device=self.device, generator=calibration_rng)
            real_scores = critic(calibration_images.float() / 127.5 - 1.0)
            fake_scores = critic(generator(latent))
            cutoff = ((real_scores.mean() + fake_scores.mean()) / 2).item()
        self.thresholds = {"vanilla": 0.5, "wgan_critic": cutoff}
        self.reset(SPLIT_SEED)

    def reset(self, seed: int) -> Observation:
        for offset, rng in enumerate((self.data_rng, self.latent_rng, self.audit_rng)):
            rng.manual_seed((seed + offset) % 2**64)
        self.previous_generated: Tensor | None = None
        self.observation = Observation()
        return self.observation

    @torch.inference_mode()
    def step(self, actions: RoundActions) -> RoundResult:
        if actions.generator not in ("normal", "clipped_normal"):
            raise ValueError(f"unknown generator action: {actions.generator}")
        if actions.evaluator not in ("uniform", "highest_error"):
            raise ValueError(f"unknown evaluator action: {actions.evaluator}")
        allowed = ("current", "replay") if self.observation.has_replay else ("current",)
        if set(actions.discriminators) != set(DETECTOR_NAMES) or any(
            action not in allowed for action in actions.discriminators.values()
        ):
            raise ValueError(f"each detector requires an action from {allowed}")

        positions = torch.randperm(
            len(self.probe_indices), device=self.device, generator=self.data_rng
        )[:self.batch_size]
        indices = self.probe_indices[positions]
        real = self.probe_images[positions].float() / 127.5 - 1.0
        latent = torch.randn(
            self.batch_size, self.generator.z_dim, device=self.device, generator=self.latent_rng
        )
        if actions.generator == "clipped_normal":
            latent.clamp_(-1.0, 1.0)
        generated = self.generator(latent)

        metrics: dict[str, float] = {}
        rewards: dict[str, float] = {}
        for name, detector in self.detectors.items():
            threshold = self.thresholds[name]
            real_acceptance = (detector(real) >= threshold).float().mean().item()
            generated_scores = detector(generated)
            fool_rate = (generated_scores >= threshold).float().mean().item()
            if actions.discriminators[name] == "replay":
                assert self.previous_generated is not None
                replay_scores = detector(self.previous_generated)
                fake_rejection = (replay_scores < threshold).float().mean().item()
            else:
                fake_rejection = 1.0 - fool_rate
            rewards[name] = (real_acceptance + fake_rejection) / 2
            metrics[f"{name}_real_acceptance"] = real_acceptance
            metrics[f"{name}_fake_rejection"] = fake_rejection
            metrics[f"{name}_current_fool_rate"] = fool_rate

        # Nearest-neighbor pixel MSE tracks repetitions within a generated lot.
        flat = generated.flatten(1)
        norms = flat.square().sum(dim=1)
        distances = (norms[:, None] + norms[None, :] - 2 * (flat @ flat.T)) / flat.shape[1]
        distances.fill_diagonal_(float("inf"))
        repeat_rate = (distances.amin(dim=1) <= 0.01).float().mean().item()
        fool_rate = sum(metrics[f"{name}_current_fool_rate"] for name in DETECTOR_NAMES) / len(DETECTOR_NAMES)
        rewards["generator"] = fool_rate - repeat_rate
        metrics["current_fool_rate"] = fool_rate
        metrics["near_repeat_rate"] = repeat_rate

        # Create labeled occlusions after generation. Audit rewards use the
        # known edits, independently of the reconstruction error used to rank.
        audit_budget = max(1, self.batch_size // 4)
        audit_order = torch.randperm(self.batch_size, device=self.device, generator=self.audit_rng)
        uniform_selection = torch.randperm(
            self.batch_size, device=self.device, generator=self.audit_rng
        )[:audit_budget]
        occluded = audit_order[:audit_budget]
        audit = generated.add(1.0).div(2.0)
        audit[occluded, :, 7:21, 7:21] = 0
        mask = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        mask[occluded] = True
        reconstructed, _ = self.autoencoder(audit)
        errors = (reconstructed - audit).square().mean(dim=(1, 2, 3))
        selected = errors.topk(audit_budget).indices if actions.evaluator == "highest_error" else uniform_selection
        found = int(mask[selected].sum().item())
        rewards["evaluator"] = found / audit_budget
        metrics["audit_mean_mse"] = errors.mean().item()
        metrics["audit_budget"] = audit_budget
        metrics["audit_occlusions_found"] = found

        self.previous_generated = generated
        self.observation = Observation(self.observation.round_index + 1, True, metrics)
        return RoundResult(self.observation, rewards, indices.tolist(), real, generated)
