"""Centralized option-level graph critic."""

from __future__ import annotations

from uav_swarm_defense.networks.graph_critic import GraphTeamCritic


class HighLevelGraphCritic(GraphTeamCritic):
    """Graph team-value critic used only during centralized training."""
