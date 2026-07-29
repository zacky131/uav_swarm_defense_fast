"""Graph sparsity and behavior diagnostics without communication terminology."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class GraphDiagnostics:
    """Accumulate edge-level actor graph behavior."""

    samples: int = 0
    candidate_edges: int = 0
    retained_edges: int = 0
    maximum_degree: int = 0
    empty_neighborhoods: int = 0
    edge_turnover: int = 0
    feasible_reachability_edges: int = 0
    reachability_edges: int = 0
    attention_entropy_sum: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        """Return raw and normalized finite graph behavior."""
        result: dict[str, float | int] = asdict(self)
        result.update(
            {
                "edge_density": self.retained_edges / max(self.candidate_edges, 1),
                "mean_degree": self.retained_edges / max(self.samples, 1),
                "empty_neighborhood_frequency": self.empty_neighborhoods / max(self.samples, 1),
                "reachability_feasible_edge_fraction": self.feasible_reachability_edges
                / max(self.reachability_edges, 1),
                "mean_attention_entropy": self.attention_entropy_sum / max(self.samples, 1),
            }
        )
        return result
