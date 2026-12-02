"""Probes of the saved checkpoints that need PyTorch: policy Q-values and robustness.

Both write small JSON files under ``<runs>/analysis`` that ``game_analysis.py`` and
``analyze.py`` read without PyTorch. Nothing is trained and no checkpoint is changed.

``q-values``   Query the Double DQN policies of every learned run (checkpoints at
               rounds 1,000 to 6,000) on states recorded in ``rounds.jsonl`` and report
               Q(action B) - Q(action A) per role and round, plus the agreement of the
               greedy actions between seeds.
``robustness`` Perturb real and generated test images with Gaussian noise and blur and
               score them with the frozen detectors and the reserved critic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from Workshop_5.src.gan import Critic, Generator

from .agents.models import generate, make_detectors
from .environment.config import CHECKPOINTS
from .environment.data import load_domain
from .environment.learning import STATE_KEYS
from .evaluate import generator_from_checkpoint, model_scores
from .metrics import balanced_accuracy, roc
from .runtime import REPO_ROOT, device_name, select_device

SEEDS = (42, 43, 44)
LEARNED_GROUPS = ("dqn-one", "dqn-two")
ALL_GROUPS = ("dqn-one", "dqn-two", "fixed-two")
STEPS = (1000, 2000, 3000, 4000, 5000, 6000)
STATE_STRIDE = 20
# Second action minus first action, per role (the names follow Game.action_names).
ACTION_PAIRS = {"generator": ("normal", "clipped"), "evaluator": ("uniform", "highest_error"),
                "smallcnn": ("current", "replay"), "vanilla": ("current", "replay")}
PERTURBATIONS = {
    "none": None,
    "noise_0.1": ("noise", 0.1), "noise_0.2": ("noise", 0.2), "noise_0.4": ("noise", 0.4),
    "blur_0.5": ("blur", 0.5), "blur_1.0": ("blur", 1.0),
}


def read_states(run: Path) -> Tensor:
    """States the policies saw: the zero state, then the summary of each previous round."""
    rows = [json.loads(line) for line in (run / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    states = [[0.0] * len(STATE_KEYS)] + [[row["metrics"][key] for key in STATE_KEYS] for row in rows[:-1]]
    return torch.tensor(states[::STATE_STRIDE])


def policy_network(online: dict) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(len(STATE_KEYS), 32), nn.ReLU(), nn.Linear(32, 2))
    net.load_state_dict(online)
    return net.eval()


def q_values(runs: Path) -> dict:
    result: dict = {"states_per_run": None, "groups": {}, "agreement": {}}
    for group in LEARNED_GROUPS:
        states = {seed: read_states(runs / "experiments" / f"{group}-{seed}") for seed in SEEDS}
        result["states_per_run"] = len(states[SEEDS[0]])
        pooled = torch.cat(list(states.values()))
        roles: dict = {}
        final_greedy: dict[str, dict[int, Tensor]] = {}
        for seed in SEEDS:
            for step in STEPS:
                path = runs / "experiments" / f"{group}-{seed}" / f"checkpoint_{step:08d}.pt"
                policies = torch.load(path, map_location="cpu", weights_only=False)["policies"]
                for role, state in policies.items():
                    with torch.no_grad():
                        q = policy_network(state["online"])(states[seed])
                        pooled_q = policy_network(state["online"])(pooled)
                    entry = roles.setdefault(role, {}).setdefault(str(step), {"mean": [], "sd": [], "greedy_second": []})
                    difference = q[:, 1] - q[:, 0]
                    entry["mean"].append(difference.mean().item())
                    entry["sd"].append(difference.std().item())
                    entry["greedy_second"].append((difference > 0).float().mean().item())
                    if step == STEPS[-1]:
                        final_greedy.setdefault(role, {})[seed] = (pooled_q[:, 1] > pooled_q[:, 0])
        result["groups"][group] = roles
        # Agreement of the greedy action of two seeds' final policies on the pooled states.
        for role, by_seed in final_greedy.items():
            matrix = {f"{a}-{b}": (by_seed[a] == by_seed[b]).float().mean().item()
                      for a in SEEDS for b in SEEDS if a < b}
            result["agreement"].setdefault(group, {})[role] = matrix
    result["action_pairs"] = {role: list(pair) for role, pair in ACTION_PAIRS.items()}
    return result


def perturb(images: Tensor, kind: tuple | None, rng: torch.Generator) -> Tensor:
    if kind is None:
        return images
    name, level = kind
    if name == "noise":
        noise = torch.randn(images.shape, device=images.device, generator=rng)
        return (images + level * noise).clamp(-1, 1)
    radius = 3
    axis = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-axis.square() / (2 * level**2))
    kernel = (kernel / kernel.sum())
    kernel2d = (kernel[:, None] * kernel[None, :])[None, None]
    return F.conv2d(F.pad(images, (radius,) * 4, mode="reflect"), kernel2d)


def auc_real_positive(real: Tensor, fake: Tensor) -> float:
    labels = torch.cat((torch.ones_like(real), torch.zeros_like(fake)))
    fpr, tpr, _ = roc(labels, torch.cat((real, fake)))
    return torch.trapezoid(tpr, fpr).item()


@torch.inference_mode()
def robustness(runs: Path, device: torch.device, examples: int, seed: int) -> dict:
    """Frozen detectors and the reserved critic under noise and blur (round-6,000 checkpoints)."""
    data = load_domain(REPO_ROOT, "fashion", device, None)
    rng = torch.Generator(device=device).manual_seed(seed)
    indices = torch.randperm(len(data.test), device=device, generator=rng)[:examples]
    real = data.test[indices]
    latent = torch.randn(len(real), 100, device=device, generator=rng)
    critic_state = torch.load(REPO_ROOT / CHECKPOINTS["wgan_critic"], map_location="cpu", weights_only=False)
    critic = Critic().to(device).eval()
    critic.load_state_dict(critic_state["critic_state_dict"])
    wgan = Generator().to(device).eval()
    wgan.load_state_dict(critic_state["generator_state_dict"])
    train = data.train[:len(real)]
    calibration = torch.randn(len(train), 100, device=device, generator=rng)
    calibration_fake = torch.cat([wgan(chunk) for chunk in calibration.split(128)])
    critic_threshold = (model_scores(critic, train.images).mean() + model_scores(critic, calibration_fake).mean()).div(2).item()

    result: dict = {"examples": len(real), "perturbations": list(PERTURBATIONS), "groups": {}}
    for group in ALL_GROUPS:
        for run_seed in SEEDS:
            path = runs / "experiments" / f"{group}-{run_seed}" / "checkpoint_00006000.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            cfg = state["config"]
            detectors = {}
            for name, model in make_detectors(cfg["detector"], cfg["detectors"], device).items():
                model.load_state_dict(state["models"][name])
                detectors[name] = (model.eval(), 0.0)
            detectors["reserved_w5_critic"] = (critic, critic_threshold)
            generator = generator_from_checkpoint(state, device)
            fake = torch.cat([generate(generator, z, y, x) for z, y, x in
                              zip(latent.split(128), real.labels.split(128), real.images.split(128))])
            entry = {}
            for label, kind in PERTURBATIONS.items():
                noise_rng = torch.Generator(device=device).manual_seed(seed + 7)
                real_view, fake_view = perturb(real.images, kind, noise_rng), perturb(fake, kind, noise_rng)
                scores = {}
                for name, (model, cutoff) in detectors.items():
                    r, f = model_scores(model, real_view), model_scores(model, fake_view)
                    scores[name] = {
                        "real_acceptance": (r >= cutoff).float().mean().item(),
                        "fool_rate": (f >= cutoff).float().mean().item(),
                        "balanced_accuracy": balanced_accuracy(r - cutoff, f - cutoff).item(),
                        "auc": auc_real_positive(r, f),
                    }
                entry[label] = scores
            result["groups"].setdefault(group, {})[str(run_seed)] = entry
    result["device"] = device_name(device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=("q-values", "robustness"))
    parser.add_argument("runs", type=Path)
    parser.add_argument("--examples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cpu")
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    destination = args.runs / "analysis"
    destination.mkdir(parents=True, exist_ok=True)
    if args.probe == "q-values":
        payload, name = q_values(args.runs), "q_values.json"
    else:
        payload = robustness(args.runs, select_device(args.gpu_index, args.device), args.examples, args.seed)
        name = "robustness.json"
    (destination / name).write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"[offline_probes] {destination / name}")


if __name__ == "__main__":
    main()
