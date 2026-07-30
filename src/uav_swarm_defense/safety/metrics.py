"""Safety-filter correction and timing statistics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from uav_swarm_defense.safety.interfaces import SafetyResult


@dataclass
class ShieldMetrics:
    """Accumulate intervention behavior separately from environment safety."""

    calls: int = 0
    active_commands: int = 0
    activated_commands: int = 0
    infeasible_calls: int = 0
    fallback_calls: int = 0
    correction_norms: list[float] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)

    def observe(self, result: SafetyResult, active_count: int) -> None:
        """Accumulate one joint filter call."""
        self.calls += 1
        self.active_commands += active_count
        self.activated_commands += int(np.count_nonzero(result.activated))
        self.infeasible_calls += int(result.infeasible)
        self.fallback_calls += int(result.fallback_used)
        self.correction_norms.extend(result.correction_norms[result.activated].tolist())
        self.latencies.append(result.latency_seconds)

    def to_dict(self) -> dict[str, float]:
        """Return finite aggregate metrics including p95 values."""
        corrections = np.asarray(self.correction_norms, dtype=float)
        latency = np.asarray(self.latencies, dtype=float)
        return {
            "shield_activation_fraction": self.activated_commands / max(self.active_commands, 1),
            "mean_action_correction_norm": float(corrections.mean()) if corrections.size else 0.0,
            "p95_action_correction_norm": float(np.percentile(corrections, 95))
            if corrections.size
            else 0.0,
            "infeasibility_rate": self.infeasible_calls / max(self.calls, 1),
            "fallback_activation_rate": self.fallback_calls / max(self.calls, 1),
            "mean_shield_latency_seconds": float(latency.mean()) if latency.size else 0.0,
            "p95_shield_latency_seconds": float(np.percentile(latency, 95))
            if latency.size
            else 0.0,
        }
