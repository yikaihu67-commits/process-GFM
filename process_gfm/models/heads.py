"""
Multi-Task Prediction Heads — Section 4.3, Eqs. (28)–(30).

Three task-specific heads operate on the prefix representation h_{i,k}:
  - Next-activity prediction (classification)
  - Remaining-time prediction (regression)
  - Risk prediction (binary classification)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActivityHead(nn.Module):
    """
    Next-activity classifier — Eq. (28).

    p_act(a | h_{i,k}) = softmax(W_a^T h + b_a)
    """

    def __init__(self, hidden_dim: int, num_activities: int):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_activities),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (B, num_activities)."""
        return self.classifier(h)


class TimeHead(nn.Module):
    """
    Remaining-time regressor — Section 4.3.

    τ_rem = affine(h_{i,k})
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Returns predicted remaining time of shape (B,)."""
        return self.regressor(h).squeeze(-1)


class RiskHead(nn.Module):
    """
    Risk classifier — Eq. (29).

    p_risk(1 | h_{i,k}) = σ(v^T h + d)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (B,)."""
        return self.classifier(h).squeeze(-1)


class MultiTaskHead(nn.Module):
    """
    Combined multi-task prediction head — Eq. (30).

    Wraps all three task-specific heads and provides a unified interface.
    """

    def __init__(self, hidden_dim: int, num_activities: int):
        super().__init__()
        self.activity_head = ActivityHead(hidden_dim, num_activities)
        self.time_head = TimeHead(hidden_dim)
        self.risk_head = RiskHead(hidden_dim)

    def forward(self, h: torch.Tensor):
        """
        Args:
            h: (B, hidden_dim) prefix representations.

        Returns:
            act_logits: (B, num_activities)
            time_pred: (B,)
            risk_logits: (B,)
        """
        return (
            self.activity_head(h),
            self.time_head(h),
            self.risk_head(h),
        )
