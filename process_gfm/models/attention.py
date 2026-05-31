"""
Heterogeneous Graph Attention Layer — Section 4.1, Eqs. (19)–(22).

Implements type-specific message passing with edge-type-specific attention
over the heterogeneous event graph.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Node / edge type constants (matching graph_builder)
NODE_TYPES = ["event", "case", "resource"]
EDGE_TYPE_TRIPLES = [
    ("event", "control_flow", "event"),
    ("event", "case_membership", "case"),
    ("event", "resource_assignment", "resource"),
    ("resource", "organisational", "resource"),
]


class HeteroGraphAttentionLayer(nn.Module):
    """
    Single layer of heterogeneous graph attention — Eqs. (19)–(22).

    For each edge type (u_type, rel, v_type):
      e_{u,v}^(ℓ) = σ(a_{ψ}^T [W_{φ(u)} h_u || W_{φ(v)} h_v || U z_{u,v}])
      α_{u,v}^(ℓ) = softmax_{N(v)}(e_{u,v})
      m_v^(ℓ) = Σ α_{u,v} W_{φ(u)} h_u
      h_v^(ℓ) = Norm(ρ(m_v + B_{φ(v)} h_v^(ℓ-1)))
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        edge_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0

        # --- Type-specific linear transforms W_{φ(v)}^(ℓ) ---
        self.node_transforms = nn.ModuleDict()
        for ntype in NODE_TYPES:
            self.node_transforms[ntype] = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # --- Type-specific residual projections B_{φ(v)}^(ℓ) ---
        self.residual_proj = nn.ModuleDict()
        for ntype in NODE_TYPES:
            self.residual_proj[ntype] = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # --- Edge-type-specific attention ---
        # U^(ℓ): shared edge feature transform
        self.edge_transform = nn.Linear(edge_dim, hidden_dim, bias=False)

        # a_{ψ}: attention vectors per edge type, per head
        self.attn_vectors = nn.ParameterDict()
        for src, rel, dst in EDGE_TYPE_TRIPLES:
            key = f"{src}__{rel}__{dst}"
            # Attention input: [W_src h_u || W_dst h_v || U z]
            # = 3 * head_dim per head
            self.attn_vectors[key] = nn.Parameter(
                torch.randn(num_heads, 3 * self.head_dim)
            )

        # Edge feature defaults (learned, since we don't have explicit edge attrs)
        self.edge_type_embed = nn.ParameterDict()
        for src, rel, dst in EDGE_TYPE_TRIPLES:
            key = f"{src}__{rel}__{dst}"
            self.edge_type_embed[key] = nn.Parameter(
                torch.randn(edge_dim)
            )

        # --- Layer norm per node type ---
        self.norms = nn.ModuleDict()
        for ntype in NODE_TYPES:
            self.norms[ntype] = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(
        self,
        node_feats: Dict[str, torch.Tensor],
        edge_indices: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for one message-passing layer.

        Args:
            node_feats: {node_type: (N_type, hidden_dim)}
            edge_indices: {"src__rel__dst": (2, E)} edge index tensors

        Returns:
            Updated node features: {node_type: (N_type, hidden_dim)}
        """
        # Collect messages per destination node type
        messages: Dict[str, List[torch.Tensor]] = {nt: [] for nt in NODE_TYPES}
        msg_counts: Dict[str, List[torch.Tensor]] = {nt: [] for nt in NODE_TYPES}

        for src_type, rel, dst_type in EDGE_TYPE_TRIPLES:
            key = f"{src_type}__{rel}__{dst_type}"
            if key not in edge_indices:
                continue

            ei = edge_indices[key]
            if ei.numel() == 0:
                continue

            src_idx, dst_idx = ei[0], ei[1]
            h_src = node_feats[src_type]
            h_dst = node_feats[dst_type]

            if src_idx.max() >= h_src.size(0) or dst_idx.max() >= h_dst.size(0):
                continue

            # Project source and destination
            h_src_proj = self.node_transforms[src_type](h_src)  # (N_src, d)
            h_dst_proj = self.node_transforms[dst_type](h_dst)  # (N_dst, d)

            # Gather features for edges
            h_src_e = h_src_proj[src_idx]  # (E, d)
            h_dst_e = h_dst_proj[dst_idx]  # (E, d)

            # Edge features (broadcast edge type embedding)
            z_e = self.edge_type_embed[key].unsqueeze(0).expand(ei.size(1), -1)
            z_proj = self.edge_transform(z_e)  # (E, d)

            # --- Multi-head attention --- Eq. (19)
            E_edges = ei.size(1)
            h_src_mh = h_src_e.view(E_edges, self.num_heads, self.head_dim)
            h_dst_mh = h_dst_e.view(E_edges, self.num_heads, self.head_dim)
            z_mh = z_proj.view(E_edges, self.num_heads, self.head_dim)

            # Concatenate and compute attention scores
            attn_input = torch.cat([h_src_mh, h_dst_mh, z_mh], dim=-1)  # (E, H, 3d_h)
            attn_vec = self.attn_vectors[key]  # (H, 3d_h)
            e_raw = (attn_input * attn_vec.unsqueeze(0)).sum(dim=-1)  # (E, H)
            e_raw = F.leaky_relu(e_raw, 0.2)

            # --- Softmax over neighbourhood --- Eq. (20)
            # Scatter-based softmax per destination node
            alpha = self._scatter_softmax(e_raw, dst_idx, h_dst.size(0))  # (E, H)
            alpha = self.dropout(alpha)

            # --- Weighted message --- Eq. (21)
            msg = alpha.unsqueeze(-1) * h_src_mh  # (E, H, d_h)
            msg = msg.reshape(E_edges, self.hidden_dim)  # (E, d)

            # Scatter-add messages to destination nodes
            out = torch.zeros_like(h_dst)
            out.scatter_add_(0, dst_idx.unsqueeze(-1).expand(-1, self.hidden_dim), msg)

            messages[dst_type].append(out)

        # --- Update node states --- Eq. (22)
        output = {}
        for ntype in NODE_TYPES:
            h_prev = node_feats[ntype]
            if not messages[ntype]:
                output[ntype] = h_prev
                continue

            # Sum messages from all edge types
            m_agg = torch.stack(messages[ntype]).sum(dim=0)

            # Residual + nonlinearity + normalization
            h_res = self.residual_proj[ntype](h_prev)
            h_new = self.norms[ntype](self.activation(m_agg + h_res))
            h_new = self.dropout(h_new)
            output[ntype] = h_new

        return output

    def _scatter_softmax(
        self, scores: torch.Tensor, index: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        """Numerically stable softmax over scattered indices."""
        # scores: (E, H), index: (E,)
        H = scores.size(1)

        # Max per destination for stability
        max_vals = torch.full((num_nodes, H), float("-inf"), device=scores.device)
        max_vals.scatter_reduce_(
            0, index.unsqueeze(-1).expand(-1, H), scores, reduce="amax"
        )
        scores_shifted = scores - max_vals[index]

        exp_scores = torch.exp(scores_shifted)

        # Sum per destination
        sum_exp = torch.zeros(num_nodes, H, device=scores.device)
        sum_exp.scatter_add_(0, index.unsqueeze(-1).expand(-1, H), exp_scores)

        return exp_scores / (sum_exp[index] + 1e-12)
