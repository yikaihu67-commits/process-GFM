"""
Hierarchical GNN Backbone — Section 4.1.

Stacks L heterogeneous graph attention layers to produce final node
representations h_v^(L) for all nodes in the heterogeneous event graph.
"""

from typing import Dict

import torch
import torch.nn as nn

from .embeddings import TypeSpecificEmbedding
from .attention import HeteroGraphAttentionLayer, NODE_TYPES


class HierarchicalGNNBackbone(nn.Module):
    """
    L-layer hierarchical graph backbone that jointly encodes event-level,
    case-level, and resource-level structure.

    Architecture flow:
      1. Type-specific embedding → h^(0)
      2. L × HeteroGraphAttentionLayer → h^(L)
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 8,
        num_heads: int = 4,
        edge_dim: int = 32,
        num_activities: int = 42,
        num_resources: int = 350,
        attr_dim: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Initial embedding layer — Eqs. (17)-(18)
        self.embedding = TypeSpecificEmbedding(
            hidden_dim=hidden_dim,
            num_activities=num_activities,
            num_resources=num_resources,
            attr_dim=attr_dim,
            dropout=dropout,
        )

        # Stack of L heterogeneous attention layers — Eqs. (19)-(22)
        self.layers = nn.ModuleList([
            HeteroGraphAttentionLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                edge_dim=edge_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x_event: torch.Tensor,
        x_case: torch.Tensor,
        x_resource: torch.Tensor,
        edge_indices: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass through the backbone.

        Args:
            x_event: (N_ev, 3 + attr_dim) raw event features
            x_case: (N_case, 2) raw case features
            x_resource: (N_res,) resource IDs
            edge_indices: edge index dict keyed by "src__rel__dst"

        Returns:
            Dict of final node representations {node_type: (N, hidden_dim)}
        """
        # Step 1: Type-specific embedding
        node_feats = {
            "event": self.embedding.forward_event(x_event),
            "case": self.embedding.forward_case(x_case),
            "resource": self.embedding.forward_resource(x_resource),
        }

        # Step 2: L layers of message passing
        for layer in self.layers:
            node_feats = layer(node_feats, edge_indices)

        return node_feats
