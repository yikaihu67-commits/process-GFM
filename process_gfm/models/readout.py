"""
Prefix-level Attention Readout — Section 4.1, Eqs. (23)–(25).

Aggregates node representations from the prefix subgraph into a single
prefix-level representation h_{i,k} using learned attention weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrefixAttentionReadout(nn.Module):
    """
    Attention-based readout over S_{i,k} = {v_case} ∪ {v_ev : 1 ≤ j ≤ k}.

    β_v^{(i,k)} = exp(q^T h_v^(L)) / Σ_{u ∈ S} exp(q^T h_u^(L))    — Eq. (24)
    h_{i,k} = Σ_{v ∈ S} β_v h_v^(L)                                   — Eq. (25)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_dim))

    def forward(
        self,
        h_event: torch.Tensor,
        h_case: torch.Tensor,
        batch_event: torch.Tensor | None = None,
        batch_case: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute prefix-level representation.

        Args:
            h_event: (N_ev_total, d) — event node representations in the batch
            h_case: (N_case_total, d) — case node representations in the batch
            batch_event: (N_ev_total,) — batch assignment for event nodes
            batch_case: (N_case_total,) — batch assignment for case nodes

        Returns:
            (B, d) prefix representations, one per sample in the batch.
        """
        if batch_event is None and batch_case is None:
            # Single-sample (no batching): just pool all nodes
            S = torch.cat([h_case, h_event], dim=0)  # (1 + k, d)
            scores = torch.matmul(S, self.query)      # (1 + k,)
            beta = F.softmax(scores, dim=0)            # (1 + k,)
            return (beta.unsqueeze(-1) * S).sum(dim=0, keepdim=True)  # (1, d)

        # Batched: use scatter to pool per-sample
        device = h_event.device
        B = max(
            batch_event.max().item() + 1 if batch_event.numel() > 0 else 0,
            batch_case.max().item() + 1 if batch_case.numel() > 0 else 0,
        )

        # Concatenate all nodes with their batch indices
        all_h = torch.cat([h_case, h_event], dim=0)
        all_batch = torch.cat([batch_case, batch_event], dim=0)

        # Attention scores
        scores = torch.matmul(all_h, self.query)  # (N_total,)

        # Per-sample softmax via scatter
        max_scores = torch.full((B,), float("-inf"), device=device)
        max_scores.scatter_reduce_(0, all_batch, scores, reduce="amax")
        scores_shifted = scores - max_scores[all_batch]
        exp_scores = torch.exp(scores_shifted)

        sum_exp = torch.zeros(B, device=device)
        sum_exp.scatter_add_(0, all_batch, exp_scores)
        beta = exp_scores / (sum_exp[all_batch] + 1e-12)

        # Weighted sum
        weighted = beta.unsqueeze(-1) * all_h  # (N_total, d)
        output = torch.zeros(B, all_h.size(-1), device=device)
        output.scatter_add_(
            0,
            all_batch.unsqueeze(-1).expand(-1, all_h.size(-1)),
            weighted,
        )

        return output  # (B, d)
