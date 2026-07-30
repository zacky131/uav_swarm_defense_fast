"""Benchmark padded and physically packed relation execution."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.graph_learning.packed_batching import (
    pack_encoded_ego_relations,
    packed_tensor_bytes,
)
from uav_swarm_defense.graph_learning.packed_message_passing import (
    packed_relation_update,
)
from uav_swarm_defense.graph_learning.packed_schema import PackedRelationBatch
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock


def _tensor_bytes(values: tuple[Tensor, ...]) -> int:
    return sum(value.numel() * value.element_size() for value in values)


def _pack_and_update(
    block: RelationUpdateBlock,
    pack_function: Callable[[], PackedRelationBatch],
) -> Tensor:
    return packed_relation_update(block, pack_function())


def _measure(
    function: Callable[[], object],
    device: torch.device,
    warmup: int,
    iterations: int,
) -> tuple[float, int]:
    for _ in range(warmup):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(iterations):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
    else:
        peak = 0
    return (time.perf_counter() - start) / iterations, peak


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("padded_dense", "packed_sparse"),
        default=("padded_dense", "packed_sparse"),
    )
    parser.add_argument("--top-k", nargs="+", default=("1", "2", "4", "8", "full"))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(1, 4, 32, 1024))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite sparse benchmark: {output}")
    device = select_device(args.device)
    algorithm, checkpoint = restore_algorithm(
        args.checkpoint,
        device,
        actor_only=True,
    )
    encoder = getattr(algorithm.actor, "encoder", None)
    if encoder is None or not getattr(encoder, "layers", None):
        raise ValueError("sparse benchmark requires a relation actor checkpoint")
    block = encoder.layers[0]
    if not isinstance(block, RelationUpdateBlock):
        raise TypeError("relation actor has an unexpected message block")
    environment = checkpoint["environment_config"]
    max_defenders = int(environment["defenders"]["max_count"])
    max_attackers = int(environment["attackers"]["max_count"])
    embedding = int(encoder.output_dim)
    dd_edge_dim = cast(nn.Linear, block.dd_edge_encoder[0]).in_features
    da_edge_dim = cast(nn.Linear, block.da_edge_encoder[0]).in_features
    generator = torch.Generator(device=device).manual_seed(450)
    results: list[dict[str, object]] = []
    for batch_size in args.batch_sizes:
        ego = torch.randn(batch_size, embedding, generator=generator, device=device)
        defenders = torch.randn(
            batch_size,
            max_defenders,
            embedding,
            generator=generator,
            device=device,
        )
        attackers = torch.randn(
            batch_size,
            max_attackers,
            embedding,
            generator=generator,
            device=device,
        )
        asset = torch.randn(batch_size, embedding, generator=generator, device=device)
        dd_edges = torch.randn(
            batch_size,
            max_defenders,
            dd_edge_dim,
            generator=generator,
            device=device,
        )
        da_edges = torch.randn(
            batch_size,
            max_attackers,
            da_edge_dim,
            generator=generator,
            device=device,
        )
        for top_k_text in args.top_k:
            top_k = max(max_defenders, max_attackers) if top_k_text == "full" else int(top_k_text)
            defender_mask = torch.zeros(
                batch_size,
                max_defenders,
                dtype=torch.bool,
                device=device,
            )
            attacker_mask = torch.zeros(
                batch_size,
                max_attackers,
                dtype=torch.bool,
                device=device,
            )
            defender_mask[:, : min(top_k, max_defenders)] = True
            attacker_mask[:, : min(top_k, max_attackers)] = True
            packed = pack_encoded_ego_relations(
                ego,
                defenders,
                defender_mask,
                attackers,
                attacker_mask,
                asset,
                dd_edges,
                da_edges,
            )
            expected = block(
                ego,
                defenders,
                defender_mask,
                attackers,
                attacker_mask,
                asset,
                dd_edges,
                da_edges,
            )
            packed_output = packed_relation_update(block, packed)
            maximum_error = float((expected - packed_output).abs().max())
            pack_function = partial(
                pack_encoded_ego_relations,
                ego,
                defenders,
                defender_mask,
                attackers,
                attacker_mask,
                asset,
                dd_edges,
                da_edges,
            )

            functions = {
                "padded_dense": partial(
                    block,
                    ego,
                    defenders,
                    defender_mask,
                    attackers,
                    attacker_mask,
                    asset,
                    dd_edges,
                    da_edges,
                ),
                "packed_sparse": partial(packed_relation_update, block, packed),
            }
            packed_end_to_end = partial(_pack_and_update, block, pack_function)
            packing_latency, _ = _measure(
                pack_function,
                device,
                args.warmup,
                args.iterations,
            )
            packed_end_to_end_latency, packed_end_to_end_peak = _measure(
                packed_end_to_end,
                device,
                args.warmup,
                args.iterations,
            )
            dense_bytes = _tensor_bytes(
                (
                    ego,
                    defenders,
                    defender_mask,
                    attackers,
                    attacker_mask,
                    asset,
                    dd_edges,
                    da_edges,
                )
            )
            for backend in args.backends:
                latency, peak = _measure(
                    functions[backend],
                    device,
                    args.warmup,
                    args.iterations,
                )
                results.append(
                    {
                        "backend": backend,
                        "top_k": top_k_text,
                        "batch_size": batch_size,
                        "node_capacity": 1 + max_defenders + max_attackers + 1,
                        "candidate_edges": batch_size * (max_defenders + max_attackers + 1),
                        "retained_edges": int(packed.edge_src.numel()),
                        "latency_seconds": latency,
                        "materialization_latency_seconds": (
                            0.0 if backend == "padded_dense" else packing_latency
                        ),
                        "end_to_end_latency_seconds": (
                            latency if backend == "padded_dense" else packed_end_to_end_latency
                        ),
                        "tensor_storage_bytes": (
                            dense_bytes
                            if backend == "padded_dense"
                            else packed_tensor_bytes(packed)
                        ),
                        "peak_device_memory_bytes": (
                            peak if backend == "padded_dense" else max(peak, packed_end_to_end_peak)
                        ),
                        "maximum_absolute_error_vs_padded": maximum_error,
                    }
                )
    output.mkdir(parents=True)
    (output / "benchmark_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(output / "benchmark_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
