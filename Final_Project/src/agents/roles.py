"""The three kinds of agent in the game: generator, detector and evaluator.

Every agent owns one model, its Adam optimizer, an action menu and, in the learned
conditions, a Double DQN policy. It exposes the same three steps:

* ``perceive(observation)`` stores the summary of the previous round.
* ``act(round_index)`` chooses an action: the policy picks it, or the fixed schedule
  alternates action 0 and 1 by round when there is no policy.
* ``learn(action, reward, next_observation)`` adds the transition to the policy
  replay buffer and takes one Q-learning step.

``Game.step`` calls these methods in the order of the round, so the order of the
random draws and of the updates is the one of the specification.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..metrics import balanced_accuracy
from .models import detector_loss, generate
from .policy import Policy

IMAGE_LR = 2e-4
IMAGE_BETAS = (0.5, 0.999)


class Agent:
    """Common behaviour: a model, its optimizer, an action menu and an optional policy."""

    role = "agent"
    actions: tuple[str, ...] = ("0", "1")

    def __init__(self, name: str, model: nn.Module | None) -> None:
        self.name = name
        self.model = model
        self.optimizer = (
            torch.optim.Adam(model.parameters(), lr=IMAGE_LR, betas=IMAGE_BETAS) if model is not None else None
        )
        self.policy: Policy | None = None
        self.state: Tensor | None = None

    # -- percibir, actuar, aprender -------------------------------------------------
    def perceive(self, observation: Tensor) -> None:
        self.state = observation

    def legal_actions(self, round_index: int) -> int:
        return len(self.actions)

    def act(self, round_index: int) -> int:
        if self.policy is None:
            # The fixed control alternates both options under the same update budget.
            return round_index % 2
        assert self.state is not None, "perceive() must run before act()"
        return self.policy.select(self.state, self.legal_actions(round_index))

    def learn(self, action: int, reward: float, next_observation: Tensor) -> float | None:
        if self.policy is None:
            return None
        assert self.state is not None
        return self.policy.update(self.state, action, reward, next_observation, len(self.actions))

    # -- shared helpers -----------------------------------------------------------------
    def optimize(self, loss: Tensor) -> float:
        assert self.optimizer is not None
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return float(loss.item())


class GeneratorAgent(Agent):
    """Chooses how latent vectors are sampled and updates the image generator.

    The model is None in the no-GAN control: the agent then has no policy, no update
    and returns a deterministic transform of the real batch.
    """

    role = "generator"
    actions = ("normal", "clipped")

    def __init__(self, model: nn.Module | None) -> None:
        super().__init__("generator", model)

    @property
    def active(self) -> bool:
        return self.model is not None

    @property
    def latent_width(self) -> int:
        return self.model.z_dim if self.model is not None else 100

    def sample_latents(self, count: int, rng: torch.Generator, action: int, device: torch.device
                       ) -> tuple[Tensor, Tensor]:
        latent, probe_latent = torch.randn(2, count, self.latent_width, device=device, generator=rng).unbind()
        if action:
            latent.clamp_(-1, 1)
            probe_latent.clamp_(-1, 1)
        return latent, probe_latent

    def generate(self, latent: Tensor, labels: Tensor, reference: Tensor, *, train: bool = False) -> Tensor:
        if self.model is not None:
            self.model.train(train)
        return generate(self.model, latent, labels, reference)

    def update(self, detectors: Iterable[nn.Module], latent: Tensor, labels: Tensor, reference: Tensor) -> float:
        """One generator step against the logits of every detector."""
        detectors = list(detectors)
        # Preserve gradients through the detectors' inputs for the generator update.
        for model in detectors:
            model.requires_grad_(False)
        try:
            new_fake = self.generate(latent, labels, reference, train=True)
            objective = torch.stack([F.softplus(-model(new_fake)).mean() for model in detectors])
            return self.optimize(objective.mean())
        finally:
            for model in detectors:
                model.requires_grad_(True)

    @staticmethod
    def reward(fool_rate: float, repeats: float) -> float:
        return fool_rate - repeats


class DetectorAgent(Agent):
    """Learns to separate real from synthetic images and chooses what synthetic batch to use."""

    role = "detector"
    actions = ("current", "replay")

    def legal_actions(self, round_index: int) -> int:
        # Replay needs a previous batch, so it first becomes legal in round 2.
        return 1 if round_index == 0 else 2

    def update(self, real: Tensor, fake: Tensor) -> float:
        return self.optimize(detector_loss(self.model.train(), real, fake))

    @torch.no_grad()
    def scores(self, real: Tensor, fake: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.model.eval()(torch.cat((real, fake))).flatten()
        return tuple(logits.split((len(real), len(fake))))

    @staticmethod
    def reward(before: tuple[Tensor, Tensor], after: tuple[Tensor, Tensor]) -> float:
        return float((balanced_accuracy(*after) - balanced_accuracy(*before)).item())


class EvaluatorAgent(Agent):
    """Owns the autoencoder and chooses between a uniform audit and the largest errors."""

    role = "evaluator"
    actions = ("uniform", "highest_error")

    def __init__(self, model: nn.Module) -> None:
        super().__init__("evaluator", model)

    def train_autoencoder(self, clean: Tensor) -> float:
        reconstruction, _ = self.model.train()(clean)
        return self.optimize(F.mse_loss(reconstruction, clean))

    def audit(self, fake: Tensor, action: int, rng: torch.Generator) -> tuple[float, float, float]:
        """Occlude a quarter of the images and inspect the same number of candidates."""
        size = len(fake)
        budget = max(1, size // 4)
        device = fake.device
        occluded = torch.randperm(size, device=device, generator=rng)[:budget]
        uniform = torch.randperm(size, device=device, generator=rng)[:budget]
        candidates = (fake + 1) / 2
        candidates[occluded, :, 7:21, 7:21] = 0
        mask = torch.zeros(size, dtype=torch.bool, device=device)
        mask[occluded] = True
        with torch.no_grad():
            reconstruction, latent = self.model.eval()(candidates)
            errors = (reconstruction - candidates).square().flatten(1).mean(1)
            selected = errors.topk(budget).indices if action else uniform
            return mask[selected].float().mean().item(), errors.mean().item(), latent.std(dim=0).mean().item()


def pairwise_disagreement(fooled: Tensor) -> float:
    """Mean over detector pairs of the share of fake images on which the two decisions differ."""
    pairs = list(itertools.combinations(range(len(fooled)), 2))
    if not pairs:
        return 0.0
    return sum((fooled[i] != fooled[j]).float().mean().item() for i, j in pairs) / len(pairs)
