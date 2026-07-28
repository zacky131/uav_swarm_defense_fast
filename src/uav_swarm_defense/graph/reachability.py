"""Fast approximate penetration and constant-velocity interception times."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.angles import wrap_angle


def estimate_time_to_penetration(
    positions: NDArray[np.floating],
    velocities: NDArray[np.floating],
    defense_line_x: float,
    max_time: float = 120.0,
) -> NDArray[np.float32]:
    """Estimate time to line from projected x velocity, clipping nonapproaching tracks."""
    distance = np.maximum(np.asarray(positions)[:, 0] - defense_line_x, 0.0)
    approach_speed = -np.asarray(velocities)[:, 0]
    time = np.full_like(distance, max_time, dtype=np.float64)
    np.divide(distance, approach_speed, out=time, where=approach_speed > 1e-6)
    time = np.where(distance <= 1e-6, 0.0, time)
    return np.clip(time, 0.0, max_time).astype(np.float32)


def estimate_time_to_intercept(
    defender_positions: NDArray[np.floating],
    defender_headings: NDArray[np.floating],
    defender_active: NDArray[np.bool_],
    defender_energy: NDArray[np.floating],
    attacker_positions: NDArray[np.floating],
    attacker_velocities: NDArray[np.floating],
    defender_max_speed: float,
    capture_radius: float,
    max_turn_rate: float,
    turn_delay_weight: float = 0.5,
    max_time: float = 120.0,
) -> NDArray[np.float32]:
    """Approximate interception with constant attacker velocity and bounded capture range.

    The translational time is the earliest non-negative solution of
    ``||r + v*t|| <= defender_max_speed*t + capture_radius``. Defender
    acceleration is not modeled; the optional heading delay is added only
    after a feasible, non-immediate translational interception.
    """
    relative = (
        np.asarray(attacker_positions)[None, :, :] - np.asarray(defender_positions)[:, None, :]
    )
    velocity = np.asarray(attacker_velocities)[None, :, :]
    a = np.sum(velocity * velocity, axis=-1) - defender_max_speed**2
    b = 2.0 * (np.sum(relative * velocity, axis=-1) - defender_max_speed * capture_radius)
    c = np.sum(relative * relative, axis=-1) - capture_radius**2
    result = np.full_like(c, max_time, dtype=np.float64)
    immediate = c <= 1e-10
    result[immediate] = 0.0
    unresolved = ~immediate
    linear = unresolved & (np.abs(a) < 1e-10)
    valid_linear = linear & (b < -1e-10)
    np.divide(-c, b, out=result, where=valid_linear)
    discriminant = b * b - 4.0 * a * c
    quadratic = unresolved & ~linear & (discriminant >= -1e-10)
    sqrt_discriminant = np.sqrt(np.maximum(discriminant, 0.0))
    denominator = 2.0 * np.where(quadratic, a, 1.0)
    root1 = (-b - sqrt_discriminant) / denominator
    root2 = (-b + sqrt_discriminant) / denominator
    roots = np.stack((root1, root2), axis=-1)
    roots = np.where(roots >= 0, roots, np.inf)
    earliest = np.min(roots, axis=-1)
    feasible_quadratic = quadratic & np.isfinite(earliest)
    result[feasible_quadratic] = earliest[feasible_quadratic]
    translational = np.clip(
        np.nan_to_num(result, nan=max_time, posinf=max_time, neginf=max_time),
        0.0,
        max_time,
    )
    desired = np.arctan2(relative[:, :, 1], relative[:, :, 0])
    heading_error = np.abs(wrap_angle(desired - np.asarray(defender_headings)[:, None]))
    delayed = translational.copy()
    add_delay = (translational > 0.0) & (translational < max_time)
    delayed[add_delay] += turn_delay_weight * heading_error[add_delay] / max(max_turn_rate, 1e-8)
    usable = np.asarray(defender_active) & (np.asarray(defender_energy) > 0)
    delayed[~usable, :] = max_time
    return np.clip(
        np.nan_to_num(delayed, nan=max_time, posinf=max_time, neginf=max_time),
        0,
        max_time,
    ).astype(np.float32)


def reachability_margin(
    defender_positions: NDArray[np.floating],
    defender_headings: NDArray[np.floating],
    defender_active: NDArray[np.bool_],
    defender_energy: NDArray[np.floating],
    attacker_positions: NDArray[np.floating],
    attacker_velocities: NDArray[np.floating],
    defense_line_x: float,
    defender_max_speed: float,
    capture_radius: float,
    max_turn_rate: float,
    turn_delay_weight: float,
    max_time: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Return ``(T_pen, T_int, rho=T_pen-T_int)``."""
    penetration = estimate_time_to_penetration(
        attacker_positions, attacker_velocities, defense_line_x, max_time
    )
    intercept = estimate_time_to_intercept(
        defender_positions,
        defender_headings,
        defender_active,
        defender_energy,
        attacker_positions,
        attacker_velocities,
        defender_max_speed,
        capture_radius,
        max_turn_rate,
        turn_delay_weight,
        max_time,
    )
    return penetration, intercept, penetration[None, :] - intercept
