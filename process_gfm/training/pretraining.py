"""
Self-supervised Pretraining Engine — Section 4.2.

Three pretraining objectives:
  1. Masked activity reconstruction — Eq. (26)
  2. Temporal order consistency
  3. Pseudo-labelled outcome prediction

Pretraining runs for up to 50 epochs with early stopping (Section 5).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.process_gfm import ProcessGFM
from ..data.graph_builder import NODE_EVENT
from .losses import PretrainLoss

logger = logging.getLogger(__name__)


class PretrainEngine:
    """
    Manages the self-supervised pretraining loop.

    Implements the three objectives from Section 4.2 and Eq. (27).
    """

    def __init__(
        self,
        model: ProcessGFM,
        mask_ratio: float = 0.15,
        mask_token_id: int = 0,
        lr_backbone: float = 5e-4,
        lr_head: float = 1e-3,
        lambda_mask: float = 1.0,
        lambda_ord: float = 0.5,
        lambda_out: float = 0.5,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.mask_ratio = mask_ratio
        self.mask_token_id = mask_token_id

        self.loss_fn = PretrainLoss(lambda_mask, lambda_ord, lambda_out)

        # Separate param groups (Section 5)
        self.optimizer = torch.optim.Adam([
            {"params": model.backbone.parameters(), "lr": lr_backbone},
            {"params": model.readout.parameters(), "lr": lr_head},
            {"params": model.mask_head.parameters(), "lr": lr_head},
            {"params": model.order_head.parameters(), "lr": lr_head},
            {"params": model.outcome_head.parameters(), "lr": lr_head},
        ])

    # ------------------------------------------------------------------
    # Activity masking
    # ------------------------------------------------------------------
    def _apply_mask(self, data) -> tuple:
        """
        Randomly mask event activity labels and return mask info.

        Returns:
            data: modified HeteroData with masked activities
            mask_indices: indices of masked event nodes
            true_labels: original activity IDs of masked nodes
        """
        x_event = data[NODE_EVENT].x
        n_events = x_event.size(0)
        n_mask = max(1, int(n_events * self.mask_ratio))

        perm = torch.randperm(n_events, device=x_event.device)
        mask_indices = perm[:n_mask]

        # Save original activity IDs
        true_labels = x_event[mask_indices, 0].long().clone()

        # Replace with mask token
        x_event[mask_indices, 0] = float(self.mask_token_id)

        return data, mask_indices, true_labels

    # ------------------------------------------------------------------
    # Temporal order sampling
    # ------------------------------------------------------------------
    def _sample_temporal_pairs(
        self, node_feats: Dict[str, torch.Tensor], data
    ) -> tuple:
        """
        Sample event pairs and labels for temporal order consistency.

        Positive: (e_a, e_b) where a precedes b in the trace.
        Negative: reversed pairs.
        """
        h_event = node_feats["event"]
        n = h_event.size(0)
        if n < 2:
            return None, None, None

        n_pairs = min(n // 2, 32)
        indices = torch.randperm(n, device=h_event.device)[: n_pairs * 2]
        idx_a = indices[:n_pairs]
        idx_b = indices[n_pairs:]

        # Use raw timestamp ordering as ground truth
        ts = data[NODE_EVENT].x[:, 1]
        labels = (ts[idx_a] < ts[idx_b]).float()

        return h_event[idx_a], h_event[idx_b], labels

    # ------------------------------------------------------------------
    # Pseudo outcome labels
    # ------------------------------------------------------------------
    def _get_pseudo_outcome(self, data) -> Optional[torch.Tensor]:
        """Get pseudo outcome labels if available."""
        if hasattr(data, "y_risk"):
            y = data.y_risk
            if y.dim() == 0:
                y = y.unsqueeze(0)
            return y
        return None

    # ------------------------------------------------------------------
    # Single step
    # ------------------------------------------------------------------
    def train_step(self, data) -> Dict[str, float]:
        """Execute one pretraining step on a single batch."""
        self.model.train()
        data = data.to(self.device)

        # --- Masked activity reconstruction ---
        data, mask_indices, true_labels = self._apply_mask(data)

        batch_event = data[NODE_EVENT].batch if hasattr(data[NODE_EVENT], "batch") else None
        batch_case = data["case"].batch if hasattr(data["case"], "batch") else None

        mask_logits = self.model.forward_masked_activity(
            data, mask_indices, batch_event, batch_case
        )

        # Also get full encoding for other objectives
        h_prefix, node_feats = self.model.encode(data, batch_event, batch_case)

        # --- Temporal order consistency ---
        h_a, h_b, order_labels = self._sample_temporal_pairs(node_feats, data)
        order_logits = None
        if h_a is not None:
            order_logits = self.model.forward_temporal_order(h_a, h_b)

        # --- Pseudo outcome prediction ---
        outcome_targets = self._get_pseudo_outcome(data)
        outcome_logits = None
        if outcome_targets is not None:
            outcome_logits = self.model.forward_pseudo_outcome(h_prefix)

        # --- Loss ---
        losses = self.loss_fn(
            mask_logits=mask_logits,
            mask_targets=true_labels,
            order_logits=order_logits,
            order_targets=order_labels,
            outcome_logits=outcome_logits,
            outcome_targets=outcome_targets,
        )

        self.optimizer.zero_grad()
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return {k: v.item() for k, v in losses.items()}

    # ------------------------------------------------------------------
    # Full epoch
    # ------------------------------------------------------------------
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Run one full pretraining epoch."""
        epoch_losses: Dict[str, list] = {}

        for batch in dataloader:
            step_losses = self.train_step(batch)
            for k, v in step_losses.items():
                epoch_losses.setdefault(k, []).append(v)

        return {k: np.mean(v) for k, v in epoch_losses.items()}

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validation pass (same objectives, no gradient)."""
        self.model.eval()
        epoch_losses: Dict[str, list] = {}

        for batch in dataloader:
            batch = batch.to(self.device)
            batch, mask_idx, true_lab = self._apply_mask(batch)

            be = batch[NODE_EVENT].batch if hasattr(batch[NODE_EVENT], "batch") else None
            bc = batch["case"].batch if hasattr(batch["case"], "batch") else None

            mask_logits = self.model.forward_masked_activity(batch, mask_idx, be, bc)
            h_prefix, node_feats = self.model.encode(batch, be, bc)

            h_a, h_b, ol = self._sample_temporal_pairs(node_feats, batch)
            o_logits = self.model.forward_temporal_order(h_a, h_b) if h_a is not None else None
            ot = self._get_pseudo_outcome(batch)
            out_logits = self.model.forward_pseudo_outcome(h_prefix) if ot is not None else None

            losses = self.loss_fn(
                mask_logits=mask_logits, mask_targets=true_lab,
                order_logits=o_logits, order_targets=ol,
                outcome_logits=out_logits, outcome_targets=ot,
            )
            for k, v in losses.items():
                epoch_losses.setdefault(k, []).append(v.item())

        return {k: np.mean(v) for k, v in epoch_losses.items()}

    # ------------------------------------------------------------------
    # Full pretraining loop with early stopping
    # ------------------------------------------------------------------
    def pretrain(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        patience: int = 10,
        save_path: Optional[str] = None,
    ) -> Dict[str, list]:
        """
        Full pretraining loop — Section 5.

        50 epochs with early stopping on validation loss.
        """
        history = {"train": [], "val": []}
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            history["train"].append(train_metrics)
            history["val"].append(val_metrics)

            logger.info(
                f"Epoch {epoch}/{epochs} | "
                f"Train loss: {train_metrics['loss_total']:.4f} | "
                f"Val loss: {val_metrics['loss_total']:.4f}"
            )

            # Early stopping
            if val_metrics["loss_total"] < best_val_loss:
                best_val_loss = val_metrics["loss_total"]
                patience_counter = 0
                if save_path:
                    torch.save(self.model.state_dict(), save_path)
                    logger.info(f"  Saved best model to {save_path}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"  Early stopping at epoch {epoch}")
                    break

        # Load best model if saved
        if save_path:
            self.model.load_state_dict(torch.load(save_path, weights_only=True))

        return history
