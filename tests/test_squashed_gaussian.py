"""Squashed Gaussian numerical and gradient tests."""

import torch

from uav_swarm_defense.learning.distributions import SquashedGaussian


def test_sample_bounds_and_log_probability_consistency() -> None:
    torch.manual_seed(3)
    distribution = SquashedGaussian(torch.zeros(32, 2), torch.zeros(2))
    action, log_probability, entropy, _latent = distribution.sample()
    evaluated, evaluated_entropy = distribution.evaluate_actions(action)
    assert torch.all(action >= -1) and torch.all(action <= 1)
    assert log_probability.shape == (32,)
    assert torch.allclose(log_probability, evaluated, atol=2e-5)
    assert torch.allclose(entropy, evaluated_entropy, atol=2e-5)


def test_boundary_log_probability_has_finite_gradients() -> None:
    mean = torch.zeros(2, 2, requires_grad=True)
    distribution = SquashedGaussian(mean, torch.zeros(2))
    action = torch.tensor([[1.0, -1.0], [0.999999, -0.999999]])
    log_probability, _entropy = distribution.evaluate_actions(action)
    (-log_probability.mean()).backward()
    assert torch.isfinite(log_probability).all()
    assert mean.grad is not None and torch.isfinite(mean.grad).all()
