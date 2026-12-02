"""Paths and device selection shared by training and evaluation entry points."""

from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent


def select_device(index: int, backend: str = "auto") -> torch.device:
    if backend == "cpu" or (backend == "auto" and not torch.cuda.is_available()):
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        return torch.device("cpu")
    if not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
        raise SystemExit("No CUDA or ROCm GPU at --gpu-index.")
    return torch.device("cuda", index)


def device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
