"""
Full ProcessGFM Model Assembly — Section 4.

Combines:
  1. Hierarchical GNN Backbone (Section 4.1)
  2. Prefix Attention Readout (Section 4.1, Eqs. 23-25)
  3. Multi-Task Prediction Heads (Section 4.3)
  4. Domain Alignment Module (Section 4.4)

Also exposes pretraining forward methods for the three
self-supervised objectives (Section 4.2).
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import HierarchicalGNNBackbone
from .readout import PrefixAttentionReadout
from .heads import MultiTaskHead
from .domain_alignment import DomainClassifier
from ..data.graph_builder import (
    NODE_EVENT, NODE_CASE, NODE_RESOURCE,
    EDGE_CF, EDGE_CASE, EDGE_RES, EDGE_ORG,
)


def _build_edge_dict(data) -> Dict[str, torch.Tensor]:
    """Convert HeteroData edge storage to the flat key format used by attention layers."""
    mapping = {
        (NODE_EVENT, EDGE_CF, NODE_EVENT): f"{NODE_EVENT}__control_flow__{NODE_EVENT}",
        (NODE_EVENT, EDGE_CASE, NODE_CASE): f"{NODE_EVENT}__case_membership__{NODE_CASE}",
        (NODE_EVENT, EDGE_RES, NODE_RESOURCE): f"{NODE_EVENT}__resource_assignment__{NODE_RESOURCE}",
        (NODE_RESOURCE, EDGE_ORG, NODE_RESOURCE): f"{NODE_RESOURCE}__organisational__{NODE_RESOURCE}",
    }
    result = {}
    for pyg_key, flat_key in mapping.items():
        store = data[pyg_key]
        if hasattr(store, "edge_index") and store.edge_index is not None:
            result[flat_key] = store.edge_index
    return result


class ProcessGFM(nn.Module):
    """
    ProcessGFM: domain-specific graph pretraining prototype for
    predictive process monitoring.

    Supports two modes:
      - Pretraining: self-supervised objectives (masked activity,
        temporal order, pseudo outcome)
      - Fine-tuning: multi-task prediction + domain alignment
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 8,
        num_heads: int = 4,
        edge_dim: int = 32,
        num_activities: int = 42,
        num_resources: int = 350,
        num_domains: int = 4,
        attr_dim: int = 0,
        dropout: float = 0.2,
        lambda_dom: float = 0.5,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_activities = num_activities

        # --- Backbone (shared across all tasks) ---
        self.backbone = HierarchicalGNNBackbone(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            edge_dim=edge_dim,
            num_activities=num_activities,
            num_resources=num_resources,
            attr_dim=attr_dim,
            dropout=dropout,
        )

        # --- Prefix readout ---
        self.readout = PrefixAttentionReadout(hidden_dim)

        # --- Multi-task heads (Section 4.3) ---
        self.task_heads = MultiTaskHead(hidden_dim, num_activities)

        # --- Domain alignment (Section 4.4) ---
        self.domain_classifier = DomainClassifier(
            hidden_dim, num_domains, alpha=lambda_dom
        )

        # --- Pretraining heads (Section 4.2) ---
        # Masked activity reconstruction head
        self.mask_head = nn.Linear(hidden_dim, num_activities)
        # Temporal order consistency head (binary: correct order or not)
        self.order_head = nn.Linear(hidden_dim * 2, 1)
        # Pseudo outcome prediction head
        self.outcome_head = nn.Linear(hidden_dim, 1)

    # ------------------------------------------------------------------
    # Core forward: backbone + readout
    # ------------------------------------------------------------------
    def encode(
        self,
        data,
        batch_event: Optional[torch.Tensor] = None,
        batch_case: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Encode a (batched) HeteroData into prefix representations.

        Returns:
            h_prefix: (B, hidden_dim) prefix-level representations
            node_feats: dict of final node representations
        """
        edge_indices = _build_edge_dict(data)

        node_feats = self.backbone(
            x_event=data[NODE_EVENT].x,
            x_case=data[NODE_CASE].x,
            x_resource=data[NODE_RESOURCE].x,
            edge_indices=edge_indices,
        )

        h_prefix = self.readout(
            h_event=node_feats["event"],
            h_case=node_feats["case"],
            batch_event=batch_event,
            batch_case=batch_case,
        )

        return h_prefix, node_feats

    # ------------------------------------------------------------------
    # Fine-tuning forward
    # ------------------------------------------------------------------
    def forward(
        self,
        data,
        batch_event: Optional[torch.Tensor] = None,
        batch_case: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass for fine-tuning.

        Returns dict with keys:
            act_logits, time_pred, risk_logits, domain_logits
        """
        h_prefix, _ = self.encode(data, batch_event, batch_case)
        act_logits, time_pred, risk_logits = self.task_heads(h_prefix)
        domain_logits = self.domain_classifier(h_prefix)

        return {
            "act_logits": act_logits,
            "time_pred": time_pred,
            "risk_logits": risk_logits,
            "domain_logits": domain_logits,
            "h_prefix": h_prefix,
        }

    # ------------------------------------------------------------------
    # Pretraining forwards (Section 4.2)
    # ------------------------------------------------------------------
    def forward_masked_activity(
        self,
        data,
        mask_indices: torch.Tensor,
        batch_event: Optional[torch.Tensor] = None,
        batch_case: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Masked activity reconstruction — Eq. (26).

        Args:
            data: HeteroData with masked event activity labels.
            mask_indices: (M,) indices of masked event nodes.

        Returns:
            (M, num_activities) logits for masked nodes.
        """
        _, node_feats = self.encode(data, batch_event, batch_case)
        h_masked = node_feats["event"][mask_indices]
        return self.mask_head(h_masked)

    def forward_temporal_order(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Temporal order consistency.

        Given pairs of event representations, predict whether a precedes b.

        Returns:
            (N_pairs,) logits.
        """
        combined = torch.cat([h_a, h_b], dim=-1)
        return self.order_head(combined).squeeze(-1)

    def forward_pseudo_outcome(
        self,
        h_prefix: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pseudo-labelled outcome prediction.

        Returns:
            (B,) logits for coarse outcome labels.
        """
        return self.outcome_head(h_prefix).squeeze(-1)
