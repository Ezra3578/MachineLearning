"""One adversarial learning round with separate update and reward batches.

``Game`` owns the data, the random streams and the order of the round. The
generator, the detectors and the evaluator are ``Agent`` objects (see
``agents/roles.py``) that hold their model, optimizer and policy.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from ..agents.models import ClassicalDetector, load_models, make_detectors
from ..agents.policy import Policy
from ..agents.roles import DetectorAgent, EvaluatorAgent, GeneratorAgent, pairwise_disagreement
from ..metrics import balanced_accuracy
from .data import DomainData

STATE_KEYS = ("fool_rate", "near_repeat_rate", "detector_accuracy", "detector_disagreement",
              "audit_error", "latent_spread", "replay_available")
ACTIONS = {"generator": GeneratorAgent.actions, "evaluator": EvaluatorAgent.actions}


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
        # The order of these three calls fixes the global random numbers used at initialization.
        generator, autoencoder = load_models(
            repo, config["dataset"], config["generator"], device, warm_start=warm_start
        )
        detectors = make_detectors(config["detector"], config["detectors"], device)
        for model in detectors.values():
            if isinstance(model, ClassicalDetector) and model.scaled:
                model.fit_scaler(data.train.images)  # real training images only
        self.generator_agent = GeneratorAgent(generator)
        self.detector_agents = {name: DetectorAgent(name, model) for name, model in detectors.items()}
        self.evaluator_agent = EvaluatorAgent(autoencoder)
        # Roles that choose actions, in the order detectors, evaluator, generator.
        self.agents = {**self.detector_agents, "evaluator": self.evaluator_agent}
        if self.generator_agent.active:
            self.agents["generator"] = self.generator_agent

        self.generator, self.autoencoder, self.detectors = generator, autoencoder, detectors
        self.models = {**detectors, "autoencoder": autoencoder}
        if generator is not None:
            self.models["generator"] = generator
        self.optimizers = {name: agent.optimizer for name, agent in self.detector_agents.items()}
        self.optimizers["autoencoder"] = self.evaluator_agent.optimizer
        if generator is not None:
            self.optimizers["generator"] = self.generator_agent.optimizer

        self.action_names = {name: agent.actions for name, agent in self.agents.items()}
        self.policies: dict[str, Policy] = {}
        if config["mode"] == "dqn":
            for i, (name, agent) in enumerate(self.agents.items()):
                agent.policy = Policy(len(STATE_KEYS), len(agent.actions), device, (seed + 100 + i) % 2**64)
                self.policies[name] = agent.policy
        self.previous_fake: Tensor | None = None
        self.observation = torch.zeros(len(STATE_KEYS), device=device)
        self.round = 0

    def choose_actions(self) -> dict[str, int]:
        actions = {}
        for name, agent in self.agents.items():
            agent.perceive(self.observation)
            actions[name] = agent.act(self.round)
        return actions

    @torch.no_grad()
    def detector_scores(self, real: Tensor, fake: Tensor) -> dict[str, tuple[Tensor, Tensor]]:
        return {name: agent.scores(real, fake) for name, agent in self.detector_agents.items()}

    def step(self) -> tuple[dict, Tensor]:
        # Policies see the last completed round and first-round replay is masked.
        actions = self.choose_actions()
        count = self.config["batch_size"]
        train = self.data.train.sample(count, self.rngs["train"])
        probe = self.data.probe.sample(count, self.rngs["probe"])
        latent, probe_latent = self.generator_agent.sample_latents(
            count, self.rngs["latent"], actions.get("generator", 0), self.device
        )

        with torch.no_grad():
            fake = self.generator_agent.generate(latent, train.labels, train.images)
            probe_fake = self.generator_agent.generate(probe_latent, probe.labels, probe.images)
        before = self.detector_scores(probe.images, probe_fake)

        losses = {}
        portion = count // len(self.detector_agents)
        for offset, (name, agent) in enumerate(self.detector_agents.items()):
            part = slice(offset * portion, (offset + 1) * portion)
            source = self.previous_fake if actions[name] else fake
            assert source is not None
            losses[name] = agent.update(train.images[part], source[part])
        after = self.detector_scores(probe.images, probe_fake)
        detector_acc = torch.stack([balanced_accuracy(*scores) for scores in after.values()])
        rewards = {name: DetectorAgent.reward(scores, after[name]) for name, scores in before.items()}

        if self.generator_agent.active:
            losses["generator"] = self.generator_agent.update(
                self.detectors.values(), latent, train.labels, train.images
            )

        losses["autoencoder"] = self.evaluator_agent.train_autoencoder((train.images + 1) / 2)

        with torch.no_grad():
            generated = self.generator_agent.generate(probe_latent, probe.labels, probe.images)
            scores = self.detector_scores(probe.images, generated)
            fooled = torch.stack([fake_logits >= 0 for _, fake_logits in scores.values()])
            fool_rate = fooled.float().mean().item()
            disagreement = pairwise_disagreement(fooled)
            flat = generated.flatten(1)
            squared_norm = flat.square().sum(dim=1)
            distances = (squared_norm[:, None] + squared_norm[None, :] - 2 * (flat @ flat.T)) / flat.shape[1]
            distances.fill_diagonal_(torch.inf)
            repeats = (distances.amin(dim=1) <= 0.01).float().mean().item()
        audit_reward, audit_error, latent_spread = self.evaluator_agent.audit(
            generated, actions["evaluator"], self.rngs["audit"]
        )
        rewards["evaluator"] = audit_reward
        if self.generator_agent.active:
            rewards["generator"] = GeneratorAgent.reward(fool_rate, repeats)
        metrics = dict(zip(STATE_KEYS, (fool_rate, repeats, detector_acc.mean().item(),
                                      disagreement, audit_error, latent_spread, 1.0)))
        next_observation = self.observation.new_tensor(list(metrics.values()))
        policy_losses = {
            name: agent.learn(actions[name], rewards[name], next_observation)
            for name, agent in self.agents.items() if agent.policy is not None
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
