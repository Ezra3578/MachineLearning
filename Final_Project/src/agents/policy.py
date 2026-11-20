"""Double DQN with small vector observations and a device-resident replay buffer."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

REPLAY_CAPACITY = 2048
UPDATE_BATCH = 8
TARGET_SYNC = 20
GAMMA = 0.90


class Policy:
    def __init__(self, state_size: int, actions: int, device: torch.device, seed: int) -> None:
        self.actions = actions
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.online = nn.Sequential(nn.Linear(state_size, 32), nn.ReLU(), nn.Linear(32, actions)).to(device)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=1e-3)
        self.replay = torch.zeros(REPLAY_CAPACITY, 2 * state_size + 3, device=device)
        self.state_size = state_size
        self.transitions = 0
        self.updates = 0

    @torch.no_grad()
    def select(self, state: Tensor, legal_actions: int) -> int:
        epsilon = max(0.10, 0.995**self.transitions)
        if torch.rand((), device=self.device, generator=self.rng).item() < epsilon:
            return int(torch.randint(legal_actions, (), device=self.device, generator=self.rng).item())
        return int(self.online(state)[:legal_actions].argmax().item())

    def update(self, state: Tensor, action: int, reward: float, next_state: Tensor,
               next_legal_actions: int) -> float | None:
        entry = self.replay[self.transitions % REPLAY_CAPACITY]
        n = self.state_size
        entry[:n] = state
        entry[n:2*n] = next_state
        entry[2*n:] = entry.new_tensor([action, reward, next_legal_actions])
        self.transitions += 1
        available = min(self.transitions, REPLAY_CAPACITY)
        if available < UPDATE_BATCH:
            return None

        idx = torch.randint(available, (UPDATE_BATCH,), device=self.device, generator=self.rng)
        batch = self.replay[idx]
        current, following = batch[:, :n], batch[:, n:2*n]
        action, reward, legal = batch[:, 2*n:].unbind(dim=1)
        value = self.online(current).gather(1, action.long().unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            invalid = torch.arange(self.actions, device=self.device) >= legal.unsqueeze(1)
            best = self.online(following).masked_fill(invalid, -torch.inf).argmax(dim=1, keepdim=True)
            future = self.target(following).gather(1, best).squeeze(1)
            target = reward + GAMMA * future
        loss = F.smooth_l1_loss(value, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % TARGET_SYNC == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def state_dict(self) -> dict:
        return {
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "replay": self.replay,
            "rng": self.rng.get_state(), "transitions": self.transitions, "updates": self.updates,
        }

    def load_state_dict(self, state: dict) -> None:
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.replay.copy_(state["replay"])
        self.rng.set_state(state["rng"].cpu())
        self.transitions = state["transitions"]
        self.updates = state["updates"]
