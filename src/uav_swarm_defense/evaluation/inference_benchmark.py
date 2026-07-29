"""Synchronized policy-inference latency distributions."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor


def latency_distribution(
    operation: Callable[[], Tensor],
    device: torch.device,
    iterations: int = 200,
    warmup: int = 25,
) -> dict[str, float]:
    """Measure synchronized total-operation latency percentiles."""
    if iterations <= 0 or warmup < 0:
        raise ValueError("iterations must be positive and warmup nonnegative")
    for _ in range(warmup):
        operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        start = time.perf_counter()
        operation()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples[index] = time.perf_counter() - start
    return {
        "p50_total_batch_latency_seconds": float(np.quantile(samples, 0.50)),
        "p95_total_batch_latency_seconds": float(np.quantile(samples, 0.95)),
        "p99_total_batch_latency_seconds": float(np.quantile(samples, 0.99)),
    }


def benchmark_actor_batches(
    actor: Any,
    sample_observation: Tensor,
    device: torch.device,
    batch_sizes: tuple[int, ...] = (1, 4, 8, 32, 1024),
    iterations: int = 200,
) -> dict[str, dict[str, float]]:
    """Benchmark deterministic actor decisions at explicit total batch sizes."""
    actor.eval()
    result: dict[str, dict[str, float]] = {}
    for batch_size in batch_sizes:
        observations = sample_observation[:1].to(device).expand(batch_size, -1).contiguous()

        def operation(inputs: Tensor = observations) -> Tensor:
            return actor.deterministic(inputs)

        with torch.no_grad():
            statistics = latency_distribution(
                operation,
                device,
                iterations,
            )
        p50 = statistics["p50_total_batch_latency_seconds"]
        result[str(batch_size)] = {
            **statistics,
            "amortized_p50_seconds_per_agent": p50 / batch_size,
            "decisions_per_second": batch_size / max(p50, 1e-12),
        }
    return result


def benchmark_critic_batches(
    algorithm: Any,
    sample_observation: Tensor,
    sample_state: Tensor,
    ego_dim: int,
    device: torch.device,
    batch_sizes: tuple[int, ...] = (1, 4, 8, 32, 1024),
    iterations: int = 200,
) -> dict[str, dict[str, float]]:
    """Benchmark value inference through the algorithm's actual critic interface."""
    algorithm.critic.eval()
    result: dict[str, dict[str, float]] = {}
    for batch_size in batch_sizes:
        observations = (
            sample_observation[:1].to(device).expand(batch_size, -1).contiguous()[:, None, :]
        )
        states = sample_state[None, :].to(device).expand(batch_size, -1).contiguous()
        ego_features = observations[..., :ego_dim]

        def operation(
            local: Tensor = observations,
            global_state: Tensor = states,
            ego: Tensor = ego_features,
        ) -> Tensor:
            return algorithm.values(local, global_state, ego)

        with torch.no_grad():
            statistics = latency_distribution(
                operation,
                device,
                iterations,
            )
        p50 = statistics["p50_total_batch_latency_seconds"]
        result[str(batch_size)] = {
            **statistics,
            "amortized_p50_seconds_per_value": p50 / batch_size,
            "values_per_second": batch_size / max(p50, 1e-12),
        }
    return result
