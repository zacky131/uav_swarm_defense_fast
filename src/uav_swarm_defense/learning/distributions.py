"""Numerically stable tanh-squashed diagonal Gaussian policy."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.distributions import Normal
from torch.nn import functional as functional


class SquashedGaussian:
    """A diagonal Gaussian transformed to bounded actions by ``tanh``.

    Entropy uses the sampled Monte Carlo estimate ``-log_prob`` consistently.
    """

    def __init__(self, mean: Tensor, log_std: Tensor, epsilon: float = 1e-6) -> None:
        self.mean = mean
        self.log_std = log_std.expand_as(mean)
        self.normal = Normal(mean, self.log_std.exp())
        self.epsilon = epsilon

    def log_prob_from_pre_tanh(self, pre_tanh: Tensor) -> Tensor:
        """Evaluate a latent action without an imprecise inverse transform."""
        gaussian = self.normal.log_prob(pre_tanh)
        correction = 2.0 * (
            torch.log(torch.tensor(2.0, dtype=pre_tanh.dtype, device=pre_tanh.device))
            - pre_tanh
            - functional.softplus(-2.0 * pre_tanh)
        )
        return (gaussian - correction).sum(dim=-1)

    def sample(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return action, corrected log probability, entropy estimate, and latent."""
        pre_tanh = self.normal.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = self.log_prob_from_pre_tanh(pre_tanh)
        return action, log_prob, -log_prob, pre_tanh

    def current_policy_entropy(self) -> Tensor:
        """Estimate squashed entropy from a fresh current-policy sample."""
        _action, log_prob, _entropy, _pre_tanh = self.sample()
        return -log_prob

    def evaluate_actions(self, action: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate bounded stored actions with a stable inverse tanh."""
        bounded = action.clamp(-1.0 + self.epsilon, 1.0 - self.epsilon)
        pre_tanh = torch.atanh(bounded)
        log_prob = self.log_prob_from_pre_tanh(pre_tanh)
        return log_prob, -log_prob

    def deterministic(self) -> Tensor:
        """Return the squashed Gaussian mean."""
        return torch.tanh(self.mean)
