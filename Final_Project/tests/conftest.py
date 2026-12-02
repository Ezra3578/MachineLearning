"""Shared fixtures. Run from the repository root: python -m pytest Final_Project"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_PRESENT = (REPO_ROOT / "Workshop_1/data/raw").is_dir() and (REPO_ROOT / "Workshop_2/data/splits.json").is_file()
needs_data = pytest.mark.skipif(not DATA_PRESENT, reason="Fashion-MNIST data of Workshops 1 and 2 not available")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def fashion_data(repo_root):
    """The Fashion-MNIST split used by the game, loaded once on CPU."""
    import torch
    from Final_Project.src.environment.data import load_domain

    return load_domain(repo_root, "fashion", torch.device("cpu"), None)
