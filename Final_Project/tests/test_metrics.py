"""ROC, balanced accuracy and the Frechet distance against known values."""

import pytest
import torch

from Final_Project.src.metrics import balanced_accuracy, clinical, frechet, roc


def auc(labels, scores) -> float:
    fpr, tpr, _ = roc(torch.tensor(labels), torch.tensor(scores))
    return torch.trapezoid(tpr, fpr).item()


def test_roc_auc_for_perfect_partial_and_tied_scores():
    assert auc([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1]) == pytest.approx(1.0)
    assert auc([1, 1, 0, 0], [0.9, 0.3, 0.8, 0.1]) == pytest.approx(0.75)
    assert auc([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.0)


def test_balanced_accuracy():
    real = torch.tensor([1.0, 2.0, -1.0, 3.0])   # 3 of 4 accepted
    fake = torch.tensor([-1.0, -2.0, 0.5, -3.0])  # 3 of 4 rejected
    assert balanced_accuracy(real, fake).item() == pytest.approx(0.75)
    assert balanced_accuracy(real, real).item() == pytest.approx((0.75 + 0.25) / 2)


def test_clinical_threshold_comes_from_validation_only():
    val_labels = torch.tensor([1, 1, 1, 0, 0, 0])
    val_scores = torch.tensor([0.9, 0.8, 0.4, 0.3, 0.2, 0.1])
    labels = torch.tensor([1, 1, 0, 0])
    scores = torch.tensor([0.95, 0.35, 0.5, 0.05])
    result = clinical(labels, scores, val_labels, val_scores)
    assert result["validation_threshold"] == pytest.approx(0.4)  # maximizes Youden's J on validation
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (1, 1, 1, 1)
    assert result["sensitivity"] == pytest.approx(0.5) and result["specificity"] == pytest.approx(0.5)


def test_frechet_is_zero_for_equal_samples_and_squared_shift_for_a_translation():
    generator = torch.Generator().manual_seed(0)
    real = torch.randn(600, 4, generator=generator)
    assert frechet(real, real) == pytest.approx(0.0, abs=1e-8)
    shift = torch.tensor([1.0, 2.0, 0.0, 0.0])
    # Same covariance, means differ by `shift`: the distance is |shift|^2 = 5.
    assert frechet(real, real + shift) == pytest.approx(5.0, rel=1e-6)


def test_frechet_scale_change_matches_the_closed_form():
    generator = torch.Generator().manual_seed(1)
    real = torch.randn(2000, 3, generator=generator)
    # Covariances C and 4C: tr(C + 4C - 2 (C 4C)^(1/2)) = tr(C), plus the squared difference of the means.
    expected = (real.double().var(0, unbiased=True).sum() + real.double().mean(0).square().sum()).item()
    assert frechet(real, 2 * real) == pytest.approx(expected, rel=1e-6)
