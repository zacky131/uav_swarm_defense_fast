"""Lazy Matplotlib rendering for human and RGB-array modes."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.state import EpisodeState


class Renderer:
    """Own and release optional Matplotlib resources."""

    def __init__(self, config: EnvironmentConfig, mode: str) -> None:
        self.config = config
        self.mode = mode
        self.figure: Any = None

    def render(self, state: EpisodeState) -> NDArray[np.uint8] | None:
        """Draw the current world, importing GUI libraries only on demand."""
        import matplotlib

        if self.mode == "rgb_array":
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if self.figure is None:
            dpi = 100
            self.figure = plt.figure(
                figsize=(
                    self.config.rendering.width / dpi,
                    self.config.rendering.height / dpi,
                ),
                dpi=dpi,
            )
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        arena, defenders, attackers = self.config.arena, state.defenders, state.attackers
        axis.set_xlim(arena.x_min, arena.x_max)
        axis.set_ylim(arena.y_min, arena.y_max)
        axis.axvline(arena.defense_line_x, color="black", linewidth=2)
        active = defenders.active_mask
        reserve = ~active
        axis.scatter(
            defenders.positions[reserve, 0],
            defenders.positions[reserve, 1],
            c="gray",
            marker="^",
            label="reserve",
        )
        axis.scatter(
            defenders.positions[active, 0],
            defenders.positions[active, 1],
            c="tab:blue",
            marker="^",
            label="active defender",
        )
        axis.quiver(
            defenders.positions[active, 0],
            defenders.positions[active, 1],
            np.cos(defenders.headings[active]),
            np.sin(defenders.headings[active]),
            color="tab:blue",
        )
        active_attackers = attackers.active_mask
        axis.scatter(
            attackers.positions[active_attackers, 0],
            attackers.positions[active_attackers, 1],
            c="tab:red",
            marker="x",
            label="attacker",
        )
        axis.set_title(
            f"t={state.simulation_time:.1f}s  intercepted={state.total_interceptions}  "
            f"penetrated={state.total_penetrations}"
        )
        axis.legend(loc="upper right")
        self.figure.tight_layout()
        if self.mode == "human":
            plt.pause(0.001)
            return None
        self.figure.canvas.draw()
        return np.asarray(self.figure.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()

    def close(self) -> None:
        """Release the Matplotlib figure if it was created."""
        if self.figure is not None:
            import matplotlib.pyplot as plt

            plt.close(self.figure)
            self.figure = None
