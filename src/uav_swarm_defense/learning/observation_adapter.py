"""Deterministic structured-to-flat observation conversion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray


@dataclass(frozen=True)
class ObservationLayout:
    """Documented fixed offsets in a flat local observation."""

    ego_dim: int
    defender_entity_shape: tuple[int, ...]
    defender_mask_dim: int
    attacker_entity_shape: tuple[int, ...]
    attacker_mask_dim: int
    base_summary_dim: int
    flat_dim: int
    order: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable layout."""
        result = asdict(self)
        result["order"] = list(self.order)
        return result


class ObservationAdapter:
    """Flatten observations in a stable, mask-explicit order."""

    order = (
        "ego",
        "defenders",
        "defender_mask",
        "attackers",
        "attacker_mask",
        "base_summary",
    )

    def __init__(self, observation_space: spaces.Space[Any]) -> None:
        if not isinstance(observation_space, spaces.Dict):
            raise TypeError("ObservationAdapter requires a Gymnasium Dict space")
        subspaces = observation_space.spaces
        missing = set(self.order) - set(subspaces)
        if missing:
            raise ValueError(f"observation space is missing fields: {sorted(missing)}")
        shapes = {key: tuple(subspaces[key].shape or ()) for key in self.order}
        dimensions = {key: int(np.prod(shape)) for key, shape in shapes.items()}
        self.layout = ObservationLayout(
            ego_dim=dimensions["ego"],
            defender_entity_shape=shapes["defenders"],
            defender_mask_dim=dimensions["defender_mask"],
            attacker_entity_shape=shapes["attackers"],
            attacker_mask_dim=dimensions["attacker_mask"],
            base_summary_dim=dimensions["base_summary"],
            flat_dim=sum(dimensions.values()),
            order=self.order,
        )
        self._shapes = shapes

    @property
    def flat_dim(self) -> int:
        """Return the actor input dimension."""
        return self.layout.flat_dim

    def flatten(self, observation: dict[str, Any]) -> NDArray[np.float32]:
        """Validate and flatten one structured observation."""
        parts: list[NDArray[np.float32]] = []
        for key in self.order:
            value = np.asarray(observation[key], dtype=np.float32)
            if value.shape != self._shapes[key]:
                raise ValueError(f"{key} has shape {value.shape}, expected {self._shapes[key]}")
            if not np.isfinite(value).all():
                raise ValueError(f"{key} contains non-finite values")
            parts.append(value.reshape(-1))
        result = np.concatenate(parts).astype(np.float32, copy=False)
        if result.shape != (self.flat_dim,):
            raise RuntimeError("flat observation dimension disagrees with declared layout")
        return result

    def flatten_agents(
        self, observations: dict[str, dict[str, Any]], agents: list[str]
    ) -> NDArray[np.float32]:
        """Convert all agents in one environment to ``[N, obs_dim]``."""
        return np.stack([self.flatten(observations[agent]) for agent in agents])

    def flatten_environments(
        self,
        observations: list[dict[str, dict[str, Any]]],
        agents: list[str],
    ) -> NDArray[np.float32]:
        """Convert multiple environments to ``[E, N, obs_dim]``."""
        return np.stack([self.flatten_agents(item, agents) for item in observations])
