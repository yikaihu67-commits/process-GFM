"""
Adversarial Domain Alignment — Section 4.4, Eqs. (31)–(32).

Implements the gradient reversal layer (GRL) and domain classifier
to encourage domain-invariant prefix representations.

The minimax objective:
  min_{θ,φ} max_ω [ L_task(θ,φ) - λ_dom L_dom(θ,ω) ]

is realised via GRL: during backpropagation, the gradient of L_dom w.r.t.
h_{i,k} is multiplied by -λ_dom.
"""

import torch
import torch.nn as nn
from torch.autograd import Function


class _GradientReversalFunction(Function):
    """Autograd function that reverses the gradient during backpropagation."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer (GRL).

    Passes input unchanged in forward; reverses gradient by -λ in backward.
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.alpha)

    def set_alpha(self, alpha: float) -> None:
        self.alpha = alpha


class DomainClassifier(nn.Module):
    """
    Domain classifier g_dom — Eq. (31).

    p_dom(m | h_{i,k}) = softmax(s_m^T h + t_m)

    Used with GRL to produce domain-invariant representations.
    """

    def __init__(self, hidden_dim: int, num_domains: int, alpha: float = 0.5):
        super().__init__()
        self.grl = GradientReversalLayer(alpha=alpha)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, hidden_dim) prefix representations.

        Returns:
            (B, num_domains) domain logits.
        """
        h_rev = self.grl(h)
        return self.classifier(h_rev)

    def set_lambda(self, alpha: float) -> None:
        """Update the gradient reversal strength λ_dom."""
        self.grl.set_alpha(alpha)
