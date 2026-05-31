"""
Temporal encoding utilities for ProcessGFM.

Provides sinusoidal positional encoding of timestamps, respecting both
control-flow structure and time-dependent behaviour (Section 4.1).
"""

import math

import torch
import torch.nn as nn


class TemporalEncoding(nn.Module):
    """
    Sinusoidal encoding of continuous timestamps.

    Converts a scalar timestamp into a d-dimensional vector using
    sine/cosine functions at different frequencies, similar to
    Transformer positional encoding but applied to continuous time.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        # Pre-compute frequency bands
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        self.register_buffer("div_term", div_term)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timestamps: (N,) or (N, 1) tensor of timestamps in seconds.

        Returns:
            (N, d_model) temporal encoding.
        """
        if timestamps.dim() == 1:
            timestamps = timestamps.unsqueeze(-1)  # (N, 1)

        # Normalize timestamps to hours for numerical stability
        t = timestamps / 3600.0

        pe = torch.zeros(t.size(0), self.d_model, device=t.device)
        pe[:, 0::2] = torch.sin(t * self.div_term)
        pe[:, 1::2] = torch.cos(t * self.div_term)
        return pe
