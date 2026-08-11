"""Stable integer identifiers stored in state arrays."""

from enum import IntEnum


class AttackerStrategyId(IntEnum):
    """Built-in attacker strategy identifiers."""

    DIRECT = 0
    REACTIVE = 1
    APOLLONIUS_APPROX = 2
    COORDINATED_SPLIT = 3


class DefenderRole(IntEnum):
    """Defender roles reserved for hierarchical policies."""

    RESERVE = 0
    INTERCEPTOR = 1
    SUPPORT = 2
    BLOCKER = 3
