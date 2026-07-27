"""Episode completion rules."""

from uav_swarm_defense.envs.state import EpisodeState


def update_termination(state: EpisodeState, episode_total: int, max_steps: int) -> None:
    """Set termination after resolution and truncation at the exact step limit."""
    resolved = state.total_interceptions + state.total_penetrations
    state.terminated = state.next_spawn_index >= episode_total and resolved >= episode_total
    state.truncated = state.current_step >= max_steps and not state.terminated
