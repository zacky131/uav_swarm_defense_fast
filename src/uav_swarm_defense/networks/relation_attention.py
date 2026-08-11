"""Masked typed multi-head attention over local actor relations."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def masked_softmax(scores: Tensor, mask: Tensor, dimension: int = -1) -> Tensor:
    """Softmax over valid entries, returning zero for an empty row."""
    valid = mask.bool()
    masked = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
    maximum = masked.max(dim=dimension, keepdim=True).values
    exponentials = torch.exp(masked - maximum) * valid.to(scores.dtype)
    return exponentials / exponentials.sum(dim=dimension, keepdim=True).clamp_min(1e-12)


class TypedRelationAttention(nn.Module):
    """Attend from one ego query to padded, typed relation embeddings."""

    def __init__(self, embedding_dim: int, heads: int) -> None:
        super().__init__()
        if embedding_dim % heads:
            raise ValueError("embedding dimension must be divisible by attention heads")
        self.embedding_dim = embedding_dim
        self.heads = heads
        self.head_dim = embedding_dim // heads
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.output = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self,
        ego: Tensor,
        relations: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return attended messages and weights shaped [batch, heads, relations]."""
        batch, relation_count, _ = relations.shape
        query = self.query(ego).reshape(batch, self.heads, self.head_dim)
        keys = (
            self.key(relations)
            .reshape(batch, relation_count, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        values = (
            self.value(relations)
            .reshape(batch, relation_count, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        scores = torch.einsum("bhd,bhrd->bhr", query, keys) / math.sqrt(self.head_dim)
        weights = masked_softmax(scores, mask[:, None, :].expand_as(scores))
        message = torch.einsum("bhr,bhrd->bhd", weights, values).reshape(batch, self.embedding_dim)
        return self.output(message), weights
