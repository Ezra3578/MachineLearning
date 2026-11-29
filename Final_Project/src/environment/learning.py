"""One adversarial learning round with separate update and reward batches."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from ..agents.models import detector_loss, generate, load_models, make_detectors
from ..agents.policy import Policy
from .data import DomainData

STATE_KEYS = ("fool_rate", "near_repeat_rate", "detector_accuracy", "detector_disagreement",
              "audit_error", "latent_spread", "replay_available")
ACTIONS = {"generator": ("normal", "clipped"), "evaluator": ("uniform", "highest_error")}


class Game:
    def __init__(self, data: DomainData, config: dict, repo: Path, device: torch.device,
                 *, warm_start: bool = True) -> None:
        self.data, self.config, self.device = data, config, device
        seed = config["seed"]
        torch.manual_seed(seed)
        self.rngs = {
            name: torch.Generator(device=device).manual_seed((seed + offset) % 2**64)
            for offset, name in enumerate(("train", "probe", "latent", "audit"))
        }
        self.generator, self.autoencoder = load_models(
            repo, config["dataset"], config["generator"], device, warm_start=warm_start
        )
        self.detectors = make_detectors(config["detector"], config["detectors"], device)
        self.models = {**self.detectors, "autoencoder": self.autoencoder}
        if self.generator is not None:
            self.models["generator"] = self.generator
        self.optimizers = {
            name: torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.5, 0.999))
            for name, model in self.models.items()
        }
        self.action_names = {name: ("current", "replay") for name in self.detectors}
        self.action_names["evaluator"] = ACTIONS["evaluator"]
        if self.generator is not None:
            self.action_names["generator"] = ACTIONS["generator"]
        self.policies = {
            name: Policy(len(STATE_KEYS), len(actions), device, (seed + 100 + i) % 2**64)
            for i, (name, actions) in enumerate(self.action_names.items())
        } if config["mode"] == "dqn" else {}
        self.previous_fake: Tensor | None = None
        self.observation = torch.zeros(len(STATE_KEYS), device=device)
        self.round = 0

    def choose_actions(self) -> dict[str, int]:
        if not self.policies:
            # The fixed control alternates both options under the same update budget.
            return {name: self.round % 2 for name in self.action_names}
        return {
            name: policy.select(self.observation, 1 if name in self.detectors and self.round == 0 else 2)
            for name, policy in self.policies.items()
        }

    def optimize(self, name: str, loss: Tensor) -> float:
        optimizer = self.optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return float(loss.item())

    @torch.no_grad()
    def detector_scores(self, real: Tensor, fake: Tensor) -> dict[str, tuple[Tensor, Tensor]]:
        return {
            name: tuple(model.eval()(torch.cat((real, fake))).flatten().split((len(real), len(fake))))
            for name, model in self.detectors.items()
        }

    def audit(self, fake: Tensor, action: int) -> tuple[float, float, float]:
        size = len(fake)
        budget = max(1, size // 4)
        rng = self.rngs["audit"]
        occluded = torch.randperm(size, device=self.device, generator=rng)[:budget]
        uniform = torch.randperm(size, device=self.device, generator=rng)[:budget]
        candidates = (fake + 1) / 2
        candidates[occluded, :, 7:21, 7:21] = 0
        mask = torch.zeros(size, dtype=torch.bool, device=self.device)
        mask[occluded] = True
        with torch.no_grad():
            reconstruction, latent = self.autoencoder.eval()(candidates)
            errors = (reconstruction - candidates).square().flatten(1).mean(1)
            selected = errors.topk(budget).indices if action else uniform
            return mask[selected].float().mean().item(), errors.mean().item(), latent.std(dim=0).mean().item()

    def step(self) -> tuple[dict, Tensor]:
        # Policies see the last completed round and first-round replay is masked.
        actions = self.choose_actions()
        count = self.config["batch_size"]
        train = self.data.train.sample(count, self.rngs["train"])
        probe = self.data.probe.sample(count, self.rngs["probe"])
        width = self.generator.z_dim if self.generator is not None else 100
        latent, probe_latent = torch.randn(
            2, count, width, device=self.device, generator=self.rngs["latent"]
        ).unbind()
        if actions.get("generator", 0):
            latent.clamp_(-1, 1)
            probe_latent.clamp_(-1, 1)

        with torch.no_grad():
            if self.generator is not None:
                self.generator.eval()
            fake = generate(self.generator, latent, train.labels, train.images)
            probe_fake = generate(self.generator, probe_latent, probe.labels, probe.images)
        before = self.detector_scores(probe.images, probe_fake)

        losses = {}
        portion = count // len(self.detectors)
        for offset, (name, detector) in enumerate(self.detectors.items()):
            part = slice(offset * portion, (offset + 1) * portion)
            source = self.previous_fake if actions[name] else fake
            assert source is not None
            losses[name] = self.optimize(name, detector_loss(detector.train(), train.images[part], source[part]))
        after = self.detector_scores(probe.images, probe_fake)
        detector_acc = torch.stack([balanced_accuracy(*scores) for scores in after.values()])
        rewards = {
            name: float((balanced_accuracy(*after[name]) - balanced_accuracy(*scores)).item())
            for name, scores in before.items()
        }

        if self.generator is not None:
            # Preserve gradients through the detectors' inputs for the generator update.
            for model in self.detectors.values():
                model.requires_grad_(False)
            try:
                new_fake = generate(self.generator.train(), latent, train.labels, train.images)
                objective = torch.stack([F.softplus(-model(new_fake)).mean() for model in self.detectors.values()])
                losses["generator"] = self.optimize("generator", objective.mean())
            finally:
                for model in self.detectors.values():
                    model.requires_grad_(True)

        clean = (train.images + 1) / 2
        reconstruction, _ = self.autoencoder.train()(clean)
        losses["autoencoder"] = self.optimize("autoencoder", F.mse_loss(reconstruction, clean))

        with torch.no_grad():
            if self.generator is not None:
                self.generator.eval()
            generated = generate(self.generator, probe_latent, probe.labels, probe.images)
            scores = self.detector_scores(probe.images, generated)
            fooled = torch.stack([fake_logits >= 0 for _, fake_logits in scores.values()])
            fool_rate = fooled.float().mean().item()
            disagreement = (fooled[0] != fooled[-1]).float().mean().item()
            flat = generated.flatten(1)
            squared_norm = flat.square().sum(dim=1)
            distances = (squared_norm[:, None] + squared_norm[None, :] - 2 * (flat @ flat.T)) / flat.shape[1]
            distances.fill_diagonal_(torch.inf)
            repeats = (distances.amin(dim=1) <= 0.01).float().mean().item()
        audit_reward, audit_error, latent_spread = self.audit(generated, actions["evaluator"])
        rewards["evaluator"] = audit_reward
        if self.generator is not None:
            rewards["generator"] = fool_rate - repeats
        metrics = dict(zip(STATE_KEYS, (fool_rate, repeats, detector_acc.mean().item(),
                                      disagreement, audit_error, latent_spread, 1.0)))
        next_observation = self.observation.new_tensor(list(metrics.values()))
        policy_losses = {
            name: policy.update(self.observation, actions[name], rewards[name], next_observation, 2)
            for name, policy in self.policies.items()
        }
        self.round += 1
        self.observation = next_observation
        self.previous_fake = fake
        record = {
            "round": self.round,
            "actions": {name: self.action_names[name][action] for name, action in actions.items()},
            "rewards": rewards, "metrics": metrics, "model_losses": losses, "policy_losses": policy_losses,
        }
        return record, torch.cat((probe.images[:8], generated[:8]))

    def state_dict(self) -> dict:
        return {
            "config": self.config, "round": self.round, "observation": self.observation,
            "previous_fake": self.previous_fake, "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "models": {name: model.state_dict() for name, model in self.models.items()},
            "optimizers": {name: opt.state_dict() for name, opt in self.optimizers.items()},
            "policies": {name: policy.state_dict() for name, policy in self.policies.items()},
            "rngs": {name: rng.get_state() for name, rng in self.rngs.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        if (state["cuda_rng"] is None) != (self.device.type == "cpu"):
            raise ValueError("Resume on the same backend as the checkpoint.")
        self.round = state["round"]
        self.observation.copy_(state["observation"])
        self.previous_fake = state["previous_fake"]
        if self.previous_fake is not None:
            self.previous_fake = self.previous_fake.to(self.device)
        for name, model in self.models.items():
            model.load_state_dict(state["models"][name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
        for name, policy in self.policies.items():
            policy.load_state_dict(state["policies"][name])
        for name, rng in self.rngs.items():
            rng.set_state(state["rngs"][name].cpu())
        if "cpu_rng" in state:
            torch.set_rng_state(state["cpu_rng"].cpu())
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)


def balanced_accuracy(real_logits: Tensor, fake_logits: Tensor) -> Tensor:
    return ((real_logits >= 0).float().mean() + (fake_logits < 0).float().mean()) / 2
