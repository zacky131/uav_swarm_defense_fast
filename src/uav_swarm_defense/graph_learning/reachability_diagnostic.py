"""Controlled observed/oracle reachability feature diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_edges import (
    observed_reachability_edge_features,
)
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec, StructuredActorBatch

ReachabilityVariant = Literal[
    "distance",
    "observed",
    "oracle",
    "t_pen",
    "t_int",
    "rho",
    "t_pen_t_int",
    "confidence_age",
    "reliability_gated",
]


@dataclass(frozen=True)
class ReachabilityDiagnosticManifest:
    """Deployment boundary and feature declaration for one diagnostic actor."""

    variant: ReachabilityVariant
    oracle_features: bool
    deployment_allowed: bool
    source: str


def diagnostic_manifest(
    variant: ReachabilityVariant,
    *,
    deployment_mode: bool,
) -> ReachabilityDiagnosticManifest:
    """Build a manifest and reject oracle information at deployment."""
    oracle = variant == "oracle"
    if oracle and deployment_mode:
        raise ValueError("oracle reachability diagnostic is blocked from deployment mode")
    return ReachabilityDiagnosticManifest(
        variant=variant,
        oracle_features=oracle,
        deployment_allowed=not oracle,
        source="ground_truth_simulator_state" if oracle else "decentralized_local_track",
    )


class ReliabilityGate(nn.Module):
    """Bound observed reachability messages using confidence and track age."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(2, 1)

    def forward(self, confidence: Tensor, normalized_age: Tensor, message: Tensor) -> Tensor:
        """Return finite gated messages even for extreme finite metadata."""
        metadata = torch.stack((confidence, normalized_age), dim=-1)
        gate = torch.sigmoid(self.projection(metadata))
        return torch.nan_to_num(gate * message, nan=0.0, posinf=1.0, neginf=-1.0)


class ObservedReachabilityAblation(nn.Module):
    """Produce fixed-width controlled edge features for the diagnostic variants."""

    def __init__(self, spec: GraphFeatureSpec, variant: ReachabilityVariant) -> None:
        super().__init__()
        self.spec = spec
        self.variant = variant
        self.gate = ReliabilityGate() if variant == "reliability_gated" else None

    def forward(self, batch: StructuredActorBatch) -> Tensor:
        """Return 12 edge channels while zeroing excluded analytical features."""
        full = observed_reachability_edge_features(batch, self.spec)
        if self.variant == "oracle":
            # A dedicated diagnostic vector wrapper replaces channels 7:10 with
            # truth-derived T_pen, T_int, and rho. Masks and all geometric
            # channels remain the decentralized local observation.
            full = torch.cat(
                (
                    full[..., :7],
                    batch.attacker_features[..., 7:10],
                    full[..., 10:],
                ),
                dim=-1,
            )
        # Analytical slots are T_pen=7, T_int=8, rho=9; metadata is 10:12.
        keep: dict[str, set[int]] = {
            "distance": set(),
            "observed": {7, 8, 9, 10, 11},
            "oracle": {7, 8, 9},
            "t_pen": {7},
            "t_int": {8},
            "rho": {9},
            "t_pen_t_int": {7, 8},
            "confidence_age": {10, 11},
            "reliability_gated": {9, 10, 11},
        }
        selected = keep[self.variant]
        channel_mask = full.new_tensor(
            [1.0] * 7 + [float(index in selected) for index in range(7, 12)]
        )
        result = full * channel_mask
        if self.gate is not None:
            gated_rho = self.gate(
                full[..., 10],
                full[..., 11],
                full[..., 9:10],
            )
            result = torch.cat(
                (result[..., :9], gated_rho, result[..., 10:]),
                dim=-1,
            )
        mask = batch.attacker_mask.bool().unsqueeze(-1)
        return torch.where(mask, result, torch.zeros_like(result))


def manifest_dict(manifest: ReachabilityDiagnosticManifest) -> dict[str, object]:
    """Serialize the explicit information-boundary declaration."""
    return asdict(manifest)
