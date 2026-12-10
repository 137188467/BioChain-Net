"""Awake-phase low-rank plastic adapter (LoRA) with lossless merge into slow weights.

Enables minute-level online adaptation during the Awake phase without mutating
consolidated Neocortex slow weights, and exact algebraic merge + reset during
Sleep consolidation.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PlasticLoRALinear(nn.Module):
    """Linear projection combining frozen/slow weight W with low-rank plastic bypass B @ A."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scale = alpha / float(max(1, rank))
        self.plastic_enabled = True

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.plastic_a = nn.Parameter(torch.empty(rank, in_features))
        self.plastic_b = nn.Parameter(torch.empty(out_features, rank))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.reset_plastic()

    def reset_plastic(self) -> None:
        """Initialize plastic bypass to near-zero while preserving non-zero gradient flow."""
        nn.init.kaiming_uniform_(self.plastic_a, a=math.sqrt(5))
        nn.init.normal_(self.plastic_b, mean=0.0, std=1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.plastic_enabled and self.rank > 0:
            delta = F.linear(F.linear(x, self.plastic_a), self.plastic_b)
            out = out + delta * self.scale
        return out

    @torch.no_grad()
    def merge_into_slow_weights(self) -> None:
        """Losslessly fold awake plastic adaptation into slow weight and zero-reset bypass."""
        if self.rank > 0:
            merged_delta = (self.plastic_b @ self.plastic_a) * self.scale
            self.weight.add_(merged_delta.to(self.weight.dtype))
            nn.init.kaiming_uniform_(self.plastic_a, a=math.sqrt(5))
            self.plastic_b.zero_()
