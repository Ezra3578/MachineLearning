"""Official dataset splits and independently sampled training batches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from Workshop_2.src.data import load_fashion_mnist

from .fashion import SPLIT_SEED, SPLITS_PATH


@dataclass(frozen=True)
class Batch:
    images: Tensor
    labels: Tensor

    def __len__(self) -> int:
        return self.labels.numel()

    def __getitem__(self, index: Tensor | slice) -> Batch:
        return Batch(self.images[index], self.labels[index])

    def sample(self, count: int, rng: torch.Generator) -> Batch:
        indices = torch.randint(len(self), (count,), device=self.labels.device, generator=rng)
        return self[indices]


@dataclass(frozen=True)
class DomainData:
    train: Batch
    probe: Batch
    val: Batch
    test: Batch
    classes: int


def load_domain(repo: Path, dataset: str, device: torch.device, data_root: Path | None) -> DomainData:
    def prepare(images, labels) -> Batch:
        x = torch.as_tensor(images, device=device).reshape(-1, 1, 28, 28)
        y = torch.as_tensor(labels, device=device).reshape(-1).long()
        return Batch(x.float().div_(127.5).sub_(1.0), y)

    if dataset == "fashion":
        images, labels = load_fashion_mnist(repo / "Workshop_2/data", repo / "Workshop_1/data/raw")
        indices = json.loads((repo / SPLITS_PATH).read_text(encoding="utf-8"))["indices"]
        splits = {name: prepare(images[idx], labels[idx]) for name, idx in indices.items()}
        classes = 10
    else:
        path = (data_root or repo / "Workshop_6/data") / "pneumoniamnist.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Download PneumoniaMNIST using the Workshop 6 setup.")
        with np.load(path) as data:
            splits = {name: prepare(data[f"{name}_images"], data[f"{name}_labels"])
                      for name in ("train", "val", "test")}
        classes = 2

    train = splits["train"]
    rng = torch.Generator(device=device).manual_seed(SPLIT_SEED)
    order = torch.randperm(len(train), device=device, generator=rng)
    probe_count = len(train) // 10
    return DomainData(train[order[probe_count:]], train[order[:probe_count]], splits["val"], splits["test"], classes)
