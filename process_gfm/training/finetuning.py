"""
Multi-Task Fine-Tuning Engine — Sections 4.3–4.4.

Fine-tunes the pretrained backbone with multi-task prediction heads
and adversarial domain alignment.

Training uses Adam with:
  - lr = 1e-3 for heads
  - lr = 5e-4 for backbone
  - lr = 5e-4 for domain classifier
  - Gradient clipping at 1.0
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.process_gfm import ProcessGFM
from ..data.graph_builder import NODE_EVENT
from .losses import FinetuneMultiTaskLoss

logger = logging.getLogger(__name__)


class FinetuneEngine:
    """
    Manages the multi-task fine-tuning loop with domain alignment.

    Implements Eqs. (30) and (32).
    """

    def __init__(
        self,
        model: ProcessGFM,
        mu_act: float = 1.0,
        mu_time: float = 1.0,
        mu_risk: float = 1.0,
        lambda_dom: float = 0.5,
        lr_backbone: float = 5e-4,
        lr_head: float = 1e-3,
        lr_domain: float = 5e-4,
        grad_clip: float = 1.0,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.grad_clip = grad_clip

        self.loss_fn = FinetuneMultiTaskLoss(mu_act, mu_time, mu_risk, lambda_dom)

        # Separate optimiser parameter groups (Section 5)
        self.optimizer = torch.optim.Adam([
            {"params": model.backbone.parameters(), "lr": lr_backbone},
            {"params": model.readout.parameters(), "lr": lr_head},
            {"params": model.task_heads.parameters(), "lr": lr_head},
            {"params": model.domain_classifier.parameters(), "lr": lr_domain},
        ])

    # ------------------------------------------------------------------
    # Single step
    # ------------------------------------------------------------------
    def train_step(self, data) -> Dict[str, float]:
        """Execute one fine-tuning step."""
        self.model.train()
        data = data.to(self.device)

        batch_event = data[NODE_EVENT].batch if hasattr(data[NODE_EVENT], "batch") else None
        batch_case = data["case"].batch if hasattr(data["case"], "batch") else None

        outputs = self.model(data, batch_event, batch_case)

        # Gather targets
        act_targets = data.y_act if hasattr(data, "y_act") else None
        time_targets = data.y_time if hasattr(data, "y_time") else None
        risk_targets = data.y_risk if hasattr(data, "y_risk") else None
        domain_targets = data.domain_id if hasattr(data, "domain_id") else None

        # Ensure correct tensor shapes
        if act_targets is not None and act_targets.dim() == 0:
            act_targets = act_targets.unsqueeze(0)
        if time_targets is not None and time_targets.dim() == 0:
            time_targets = time_targets.unsqueeze(0)
        if risk_targets is not None and risk_targets.dim() == 0:
            risk_targets = risk_targets.unsqueeze(0)
        if domain_targets is not None:
            if isinstance(domain_targets, int):
                B = outputs["act_logits"].size(0)
                domain_targets = torch.full((B,), domain_targets, dtype=torch.long, device=self.device)
            elif domain_targets.dim() == 0:
                domain_targets = domain_targets.unsqueeze(0)

        losses = self.loss_fn(
            act_logits=outputs["act_logits"],
            act_targets=act_targets,
            time_pred=outputs["time_pred"],
            time_targets=time_targets,
            risk_logits=outputs["risk_logits"],
            risk_targets=risk_targets,
            domain_logits=outputs["domain_logits"],
            domain_targets=domain_targets,
        )

        self.optimizer.zero_grad()
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        return {k: v.item() for k, v in losses.items()}

    # ------------------------------------------------------------------
    # Full epoch
    # ------------------------------------------------------------------
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Run one fine-tuning epoch."""
        epoch_losses: Dict[str, list] = {}

        for batch in dataloader:
            step_losses = self.train_step(batch)
            for k, v in step_losses.items():
                epoch_losses.setdefault(k, []).append(v)

        return {k: np.mean(v) for k, v in epoch_losses.items()}

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Tuple[Dict[str, float], Dict[str, list]]:
        """
        Validation pass.

        Returns:
            losses: averaged loss dict
            predictions: dict of prediction lists for metric computation
        """
        self.model.eval()
        epoch_losses: Dict[str, list] = {}
        predictions = {
            "act_preds": [], "act_targets": [],
            "time_preds": [], "time_targets": [],
            "risk_preds": [], "risk_probs": [], "risk_targets": [],
        }

        for batch in dataloader:
            batch = batch.to(self.device)
            be = batch[NODE_EVENT].batch if hasattr(batch[NODE_EVENT], "batch") else None
            bc = batch["case"].batch if hasattr(batch["case"], "batch") else None

            outputs = self.model(batch, be, bc)

            # Targets
            at = batch.y_act if hasattr(batch, "y_act") else None
            tt = batch.y_time if hasattr(batch, "y_time") else None
            rt = batch.y_risk if hasattr(batch, "y_risk") else None
            dt = batch.domain_id if hasattr(batch, "domain_id") else None

            if at is not None and at.dim() == 0:
                at = at.unsqueeze(0)
            if tt is not None and tt.dim() == 0:
                tt = tt.unsqueeze(0)
            if rt is not None and rt.dim() == 0:
                rt = rt.unsqueeze(0)
            if dt is not None:
                if isinstance(dt, int):
                    B = outputs["act_logits"].size(0)
                    dt = torch.full((B,), dt, dtype=torch.long, device=self.device)
                elif dt.dim() == 0:
                    dt = dt.unsqueeze(0)

            losses = self.loss_fn(
                act_logits=outputs["act_logits"], act_targets=at,
                time_pred=outputs["time_pred"], time_targets=tt,
                risk_logits=outputs["risk_logits"], risk_targets=rt,
                domain_logits=outputs["domain_logits"], domain_targets=dt,
            )
            for k, v in losses.items():
                epoch_losses.setdefault(k, []).append(v.item())

            # Collect predictions
            if at is not None:
                predictions["act_preds"].extend(
                    outputs["act_logits"].argmax(dim=-1).cpu().numpy().tolist()
                )
                predictions["act_targets"].extend(at.cpu().numpy().tolist())
            if tt is not None:
                predictions["time_preds"].extend(
                    outputs["time_pred"].cpu().numpy().tolist()
                )
                predictions["time_targets"].extend(tt.cpu().numpy().tolist())
            if rt is not None:
                probs = torch.sigmoid(outputs["risk_logits"])
                predictions["risk_probs"].extend(probs.cpu().numpy().tolist())
                predictions["risk_preds"].extend(
                    (probs > 0.5).long().cpu().numpy().tolist()
                )
                predictions["risk_targets"].extend(rt.cpu().numpy().tolist())

        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}
        return avg_losses, predictions

    # ------------------------------------------------------------------
    # Full fine-tuning loop
    # ------------------------------------------------------------------
    def finetune(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        patience: int = 15,
        save_path: Optional[str] = None,
    ) -> Dict[str, list]:
        """
        Full fine-tuning loop with early stopping.

        Section 5: Adam, lr=1e-3 (heads) / 5e-4 (backbone), batch_size=64.
        """
        history = {"train": [], "val": []}
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics, val_preds = self.validate(val_loader)

            history["train"].append(train_metrics)
            history["val"].append(val_metrics)

            logger.info(
                f"Epoch {epoch}/{epochs} | "
                f"Train: {train_metrics['loss_total']:.4f} | "
                f"Val: {val_metrics['loss_total']:.4f}"
            )

            # Early stopping
            if val_metrics["loss_total"] < best_val_loss:
                best_val_loss = val_metrics["loss_total"]
                patience_counter = 0
                if save_path:
                    torch.save(self.model.state_dict(), save_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"  Early stopping at epoch {epoch}")
                    break

        if save_path:
            self.model.load_state_dict(torch.load(save_path, weights_only=True))

        return history
