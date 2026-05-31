"""
Loss functions for ProcessGFM — Sections 4.2–4.4.

Pretraining loss (Eq. 27):
  L_pre = λ_mask · L_mask + λ_ord · L_ord + λ_out · L_out

Fine-tuning loss (Eq. 30 + Eq. 32):
  L = μ_act · L_act + μ_time · L_time + μ_risk · L_risk - λ_dom · L_dom
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PretrainLoss(nn.Module):
    """
    Combined pretraining loss — Eq. (27).

    L_pre(θ) = λ_mask L_mask(θ) + λ_ord L_ord(θ) + λ_out L_out(θ)
    """

    def __init__(
        self,
        lambda_mask: float = 1.0,
        lambda_ord: float = 0.5,
        lambda_out: float = 0.5,
    ):
        super().__init__()
        self.lambda_mask = lambda_mask
        self.lambda_ord = lambda_ord
        self.lambda_out = lambda_out

    def forward(
        self,
        mask_logits: Optional[torch.Tensor] = None,
        mask_targets: Optional[torch.Tensor] = None,
        order_logits: Optional[torch.Tensor] = None,
        order_targets: Optional[torch.Tensor] = None,
        outcome_logits: Optional[torch.Tensor] = None,
        outcome_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute individual and total pretraining losses.

        Returns:
            Dict with keys: loss_mask, loss_ord, loss_out, loss_total
        """
        device = mask_logits.device if mask_logits is not None else torch.device("cpu")
        losses = {}

        # Masked activity reconstruction — Eq. (26)
        if mask_logits is not None and mask_targets is not None:
            losses["loss_mask"] = F.cross_entropy(mask_logits, mask_targets)
        else:
            losses["loss_mask"] = torch.tensor(0.0, device=device)

        # Temporal order consistency
        if order_logits is not None and order_targets is not None:
            losses["loss_ord"] = F.binary_cross_entropy_with_logits(
                order_logits, order_targets.float()
            )
        else:
            losses["loss_ord"] = torch.tensor(0.0, device=device)

        # Pseudo outcome prediction
        if outcome_logits is not None and outcome_targets is not None:
            losses["loss_out"] = F.binary_cross_entropy_with_logits(
                outcome_logits, outcome_targets.float()
            )
        else:
            losses["loss_out"] = torch.tensor(0.0, device=device)

        losses["loss_total"] = (
            self.lambda_mask * losses["loss_mask"]
            + self.lambda_ord * losses["loss_ord"]
            + self.lambda_out * losses["loss_out"]
        )

        return losses


class FinetuneMultiTaskLoss(nn.Module):
    """
    Multi-task fine-tuning loss — Eqs. (30) and (32).

    L = μ_act L_act + μ_time L_time + μ_risk L_risk + λ_dom L_dom

    Note: The domain loss gradient is reversed via GRL inside the model,
    so here we simply add it (not subtract).
    """

    def __init__(
        self,
        mu_act: float = 1.0,
        mu_time: float = 1.0,
        mu_risk: float = 1.0,
        lambda_dom: float = 0.5,
    ):
        super().__init__()
        self.mu_act = mu_act
        self.mu_time = mu_time
        self.mu_risk = mu_risk
        self.lambda_dom = lambda_dom

    def forward(
        self,
        act_logits: Optional[torch.Tensor] = None,
        act_targets: Optional[torch.Tensor] = None,
        time_pred: Optional[torch.Tensor] = None,
        time_targets: Optional[torch.Tensor] = None,
        risk_logits: Optional[torch.Tensor] = None,
        risk_targets: Optional[torch.Tensor] = None,
        domain_logits: Optional[torch.Tensor] = None,
        domain_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute individual and total fine-tuning losses.

        Returns:
            Dict with keys: loss_act, loss_time, loss_risk, loss_dom, loss_total
        """
        device = (
            act_logits.device
            if act_logits is not None
            else torch.device("cpu")
        )
        losses = {}

        # Next-activity cross-entropy
        if act_logits is not None and act_targets is not None:
            losses["loss_act"] = F.cross_entropy(act_logits, act_targets)
        else:
            losses["loss_act"] = torch.tensor(0.0, device=device)

        # Remaining-time MAE
        if time_pred is not None and time_targets is not None:
            losses["loss_time"] = F.l1_loss(time_pred, time_targets)
        else:
            losses["loss_time"] = torch.tensor(0.0, device=device)

        # Risk binary cross-entropy
        if risk_logits is not None and risk_targets is not None:
            losses["loss_risk"] = F.binary_cross_entropy_with_logits(
                risk_logits, risk_targets.float()
            )
        else:
            losses["loss_risk"] = torch.tensor(0.0, device=device)

        # Domain classification cross-entropy (GRL handles sign reversal)
        if domain_logits is not None and domain_targets is not None:
            losses["loss_dom"] = F.cross_entropy(domain_logits, domain_targets)
        else:
            losses["loss_dom"] = torch.tensor(0.0, device=device)

        losses["loss_total"] = (
            self.mu_act * losses["loss_act"]
            + self.mu_time * losses["loss_time"]
            + self.mu_risk * losses["loss_risk"]
            + self.lambda_dom * losses["loss_dom"]
        )

        return losses
