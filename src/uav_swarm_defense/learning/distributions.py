"""Numerically stable tanh-squashed diagonal Gaussian policy."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.distributions import Normal


class SquashedGaussian:
    """A diagonal Gaussian transformed to bounded actions by ``tanh``.

    Entropy uses the sampled Monte Carlo estimate ``-log_prob`` consistently.
    """

    def __init__(self, mean: Tensor, log_std: Tensor, epsilon: float = 1e-6) -> None:
        self.mean = mean
        self.log_std = log_std.expand_as(mean)
        self.normal = Normal(mean, self.log_std.exp())
        self.epsilon = epsilon

    def _log_prob(self, pre_tanh: Tensor, action: Tensor) -> Tensor:
        gaussian = self.normal.log_prob(pre_tanh)
        correction = torch.log(1.0 - action.square() + self.epsilon)
        return (gaussian - correction).sum(dim=-1)

    def sample(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return action, corrected log probability, entropy estimate, and latent."""
        pre_tanh = self.normal.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = self._log_prob(pre_tanh, action)
        return action, log_prob, -log_prob, pre_tanh

    def evaluate_actions(self, action: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate bounded stored actions with a stable inverse tanh."""
        bounded = action.clamp(-1.0 + self.epsilon, 1.0 - self.epsilon)
        pre_tanh = torch.atanh(bounded)
        log_prob = self._log_prob(pre_tanh, bounded)
        return log_prob, -log_prob

    def deterministic(self) -> Tensor:
        """Return the squashed Gaussian mean."""
        return torch.tanh(self.mean)
