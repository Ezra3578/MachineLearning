"""Legal-action masking and the update of the Double DQN policy, and the agent interface."""

import torch
from torch import nn

from Final_Project.src.agents import policy as policy_module
from Final_Project.src.agents.models import (
    ClassicalDetector, MLPDetector, ResidualDetector, make_detectors,
)
from Final_Project.src.agents.policy import GAMMA, UPDATE_BATCH, Policy
from Final_Project.src.agents.roles import DetectorAgent, GeneratorAgent, pairwise_disagreement

CPU = torch.device("cpu")


def constant_q(network: nn.Sequential, values: list[float]) -> None:
    """Make the network return the same Q-values for every state."""
    with torch.no_grad():
        network[0].weight.zero_()
        network[0].bias.fill_(1.0)
        network[2].weight.zero_()
        network[2].bias.copy_(torch.tensor(values))


def test_select_never_returns_an_illegal_action():
    policy = Policy(7, 2, CPU, seed=0)
    constant_q(policy.online, [0.0, 100.0])  # the greedy action is the illegal one
    state = torch.zeros(7)
    assert {policy.select(state, legal_actions=1) for _ in range(300)} == {0}


def test_double_dqn_target_uses_only_legal_next_actions(monkeypatch):
    policy = Policy(7, 2, CPU, seed=0)
    constant_q(policy.online, [0.0, 100.0])  # the online network would pick action 1
    constant_q(policy.target, [5.0, 7.0])
    for _ in range(UPDATE_BATCH):
        loss = policy.update(torch.zeros(7), 0, 1.0, torch.ones(7), next_legal_actions=1)
    assert loss is not None
    captured = {}

    def spy(value, target):
        captured["target"] = target.detach().clone()
        return torch.zeros((), requires_grad=True) + value.sum() * 0

    monkeypatch.setattr(policy_module.F, "smooth_l1_loss", spy)
    policy.update(torch.zeros(7), 0, 1.0, torch.ones(7), next_legal_actions=1)
    # reward + gamma * Q_target(s', argmax over the legal action only) = 1 + 0.9 * 5
    assert torch.allclose(captured["target"], torch.full((UPDATE_BATCH,), 1.0 + GAMMA * 5.0))


def test_update_waits_for_a_full_batch_and_state_round_trips():
    policy = Policy(7, 2, CPU, seed=1)
    state = torch.rand(7)
    losses = [policy.update(state, i % 2, 0.5, state, 2) for i in range(UPDATE_BATCH + 2)]
    assert all(loss is None for loss in losses[:UPDATE_BATCH - 1])
    assert all(loss is not None and loss == loss for loss in losses[UPDATE_BATCH - 1:])
    assert policy.updates == 3
    copy = Policy(7, 2, CPU, seed=99)
    copy.load_state_dict(policy.state_dict())
    assert copy.transitions == policy.transitions and copy.updates == policy.updates
    assert torch.equal(copy.replay, policy.replay)
    assert all(torch.equal(a, b) for a, b in zip(copy.online.parameters(), policy.online.parameters()))


def test_agent_without_policy_alternates_and_detector_masks_replay():
    detector = DetectorAgent("smallcnn", nn.Linear(1, 1))
    assert [detector.act(r) for r in range(4)] == [0, 1, 0, 1]
    assert detector.learn(0, 0.0, torch.zeros(7)) is None
    assert detector.legal_actions(0) == 1 and detector.legal_actions(1) == 2
    assert GeneratorAgent(None).active is False


def test_pairwise_disagreement_is_the_mean_over_pairs():
    fooled = torch.tensor([[1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    assert pairwise_disagreement(fooled) == 0.5
    assert pairwise_disagreement(fooled[:1]) == 0.0  # one detector cannot disagree with itself
    assert pairwise_disagreement(fooled[:2]) == 0.5


def test_make_detectors_supports_one_two_and_four_detectors():
    for count, names in ((1, ["smallcnn"]), (2, ["smallcnn", "vanilla"]),
                         (4, ["smallcnn", "vanilla", "mlp", "residual"])):
        detectors = make_detectors("neural", count, CPU)
        assert list(detectors) == names
        for model in detectors.values():
            assert model.eval()(torch.zeros(3, 1, 28, 28)).flatten().shape == (3,)
    assert isinstance(MLPDetector(), nn.Module) and isinstance(ResidualDetector(), nn.Module)


def test_scaled_classical_detector_standardizes_with_real_training_images():
    images = torch.rand(256, 1, 28, 28) * 2 - 1
    scaled = make_detectors("classical-scaled", 1, CPU)["classical_scaled"]
    scaled.fit_scaler(images)
    features = (ClassicalDetector.features(images) - scaled.feature_mean) / scaled.feature_std
    assert torch.allclose(features.mean(0), torch.zeros(7), atol=1e-4)
    assert torch.allclose(features.std(0), torch.ones(7), atol=1e-3)
    # The scaler is saved with the model, and the original detector keeps its old state dict.
    assert {"feature_mean", "feature_std"} <= set(scaled.state_dict())
    assert set(make_detectors("classical", 1, CPU)["classical"].state_dict()) == {"classifier.weight", "classifier.bias"}
