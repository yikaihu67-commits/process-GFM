"""
Type-specific embedding layer — Section 4.1, Eqs. (17)–(18).

Each node type (event, case, resource) has a dedicated embedding function
η_{φ(v)} that maps raw attributes to a common hidden dimension d_0.
"""

import torch
import torch.nn as nn

from ..utils.temporal import TemporalEncoding


class TypeSpecificEmbedding(nn.Module):
    """
    Produces initial node representations h_v^(0) = η_{φ(v)}(x_v).

    - Event nodes: activity embedding + temporal encoding + resource embedding + attribute MLP
    - Case nodes: MLP over (trace length, duration)
    - Resource nodes: learnable embedding table
    """

    def __init__(
        self,
        hidden_dim: int,
        num_activities: int,
        num_resources: int,
        attr_dim: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # --- Event node embedding ---
        # +2 for mask token and pad token
        self.activity_embed = nn.Embedding(num_activities + 2, hidden_dim)
        self.temporal_enc = TemporalEncoding(hidden_dim)
        self.resource_embed_event = nn.Embedding(num_resources + 1, hidden_dim)

        # Optional attribute projection
        self.attr_dim = attr_dim
        if attr_dim > 0:
            self.attr_proj = nn.Linear(attr_dim, hidden_dim)

        # Combine: activity + temporal + resource (+ attr) → hidden_dim
        combine_in = hidden_dim * (3 + (1 if attr_dim > 0 else 0))
        self.event_proj = nn.Sequential(
            nn.Linear(combine_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # --- Case node embedding ---
        # Raw features: (trace_length, duration_hours)
        self.case_proj = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # --- Resource node embedding ---
        self.resource_embed = nn.Embedding(num_resources + 1, hidden_dim)

    def forward_event(self, x_event: torch.Tensor) -> torch.Tensor:
        """
        Embed event nodes.

        Args:
            x_event: (N_ev, 3 + attr_dim) — [activity_id, timestamp, resource_id, ...]

        Returns:
            (N_ev, hidden_dim)
        """
        act_ids = x_event[:, 0].long()
        timestamps = x_event[:, 1]
        res_ids = x_event[:, 2].long()

        act_emb = self.activity_embed(act_ids)          # (N, d)
        temp_emb = self.temporal_enc(timestamps)        # (N, d)
        res_emb = self.resource_embed_event(res_ids)    # (N, d)

        parts = [act_emb, temp_emb, res_emb]

        if self.attr_dim > 0 and x_event.size(1) > 3:
            attr_raw = x_event[:, 3:]
            parts.append(self.attr_proj(attr_raw))

        combined = torch.cat(parts, dim=-1)
        return self.event_proj(combined)

    def forward_case(self, x_case: torch.Tensor) -> torch.Tensor:
        """
        Embed case nodes.

        Args:
            x_case: (N_case, 2) — [trace_length, duration_hours]

        Returns:
            (N_case, hidden_dim)
        """
        return self.case_proj(x_case)

    def forward_resource(self, x_resource: torch.Tensor) -> torch.Tensor:
        """
        Embed resource nodes.

        Args:
            x_resource: (N_res,) — resource IDs

        Returns:
            (N_res, hidden_dim)
        """
        return self.resource_embed(x_resource.long())
