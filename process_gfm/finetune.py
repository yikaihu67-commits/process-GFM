"""
Fine-tuning entry point for ProcessGFM.

Usage:
    python -m process_gfm.finetune \
        --log data/bpi2017.csv \
        --pretrained checkpoints/pretrained.pt \
        --save_path checkpoints/finetuned_bpi2017.pt

    # Multi-log vocabulary (recommended for cross-log transfer):
    python -m process_gfm.finetune \
        --log data/bpi2017.csv \
        --vocab_logs data/bpi2012.csv data/bpi2017.csv data/bpi2019.csv \
        --pretrained checkpoints/pretrained.pt
"""

import argparse
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader as PyGDataLoader

from .config import ProcessGFMConfig
from .data.event_log import EventLog
from .data.graph_builder import HeteroEventGraphBuilder
from .data.dataset import ProcessDataset
from .models.process_gfm import ProcessGFM
from .training.finetuning import FinetuneEngine
from .pretrain import set_seed
from .utils.metrics import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="ProcessGFM Fine-tuning")
    parser.add_argument("--log", type=str, required=True, help="Target CSV event log path")
    parser.add_argument("--vocab_logs", nargs="*", default=[], help="Additional logs for shared vocabulary")
    parser.add_argument("--pretrained", type=str, default="", help="Pretrained model checkpoint path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--save_path", type=str, default="checkpoints/finetuned.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    config = ProcessGFMConfig()

    # ------------------------------------------------------------------
    # Load event log
    # ------------------------------------------------------------------
    logger.info(f"Loading target log: {args.log}")
    log = EventLog.from_csv(args.log, name=Path(args.log).stem)
    log.assign_risk_labels()
    logger.info(f"  {log}")

    # Build vocabulary from all relevant logs
    all_logs = [log]
    for path in args.vocab_logs:
        if path != args.log:
            extra = EventLog.from_csv(path, name=Path(path).stem)
            all_logs.append(extra)

    graph_builder = HeteroEventGraphBuilder.from_logs(all_logs)
    num_domains = len(all_logs)

    # ------------------------------------------------------------------
    # Train / val / test split — Section 5 (70/10/20)
    # ------------------------------------------------------------------
    train_log, val_log, test_log = log.split(seed=args.seed)

    train_ds = ProcessDataset(train_log, graph_builder, domain_id=0, max_prefix_len=config.data.max_prefix_len)
    val_ds = ProcessDataset(val_log, graph_builder, domain_id=0, max_prefix_len=config.data.max_prefix_len)
    test_ds = ProcessDataset(test_log, graph_builder, domain_id=0, max_prefix_len=config.data.max_prefix_len)

    logger.info(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = PyGDataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = PyGDataLoader(val_ds, batch_size=args.batch_size)
    test_loader = PyGDataLoader(test_ds, batch_size=args.batch_size)

    # ------------------------------------------------------------------
    # Build model and optionally load pretrained weights
    # ------------------------------------------------------------------
    model = ProcessGFM(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=config.model.num_heads,
        edge_dim=config.model.edge_dim,
        num_activities=graph_builder.num_activities,
        num_resources=graph_builder.num_resources,
        num_domains=num_domains,
        attr_dim=graph_builder.attr_dim,
        dropout=config.model.dropout,
        lambda_dom=config.finetune.lambda_dom,
    )

    if args.pretrained and os.path.exists(args.pretrained):
        logger.info(f"Loading pretrained weights from {args.pretrained}")
        state = torch.load(args.pretrained, weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=False)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params / 1e6:.1f}M")

    # ------------------------------------------------------------------
    # Fine-tune
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    engine = FinetuneEngine(
        model=model,
        mu_act=config.finetune.mu_act,
        mu_time=config.finetune.mu_time,
        mu_risk=config.finetune.mu_risk,
        lambda_dom=config.finetune.lambda_dom,
        lr_backbone=config.finetune.lr_backbone,
        lr_head=config.finetune.lr_head,
        lr_domain=config.finetune.lr_domain,
        grad_clip=config.finetune.grad_clip,
        device=args.device,
    )

    logger.info("Starting fine-tuning...")
    history = engine.finetune(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        patience=config.finetune.patience,
        save_path=args.save_path,
    )

    # ------------------------------------------------------------------
    # Evaluate on test set
    # ------------------------------------------------------------------
    logger.info("Evaluating on test set...")
    test_losses, test_preds = engine.validate(test_loader)

    if test_preds["act_targets"]:
        act_metrics = compute_metrics(
            "activity",
            np.array(test_preds["act_targets"]),
            np.array(test_preds["act_preds"]),
        )
        logger.info(f"Next-activity: {act_metrics}")

    if test_preds["time_targets"]:
        time_metrics = compute_metrics(
            "time",
            np.array(test_preds["time_targets"]),
            np.array(test_preds["time_preds"]),
        )
        logger.info(f"Remaining time: {time_metrics}")

    if test_preds["risk_targets"]:
        risk_metrics = compute_metrics(
            "risk",
            np.array(test_preds["risk_targets"]),
            np.array(test_preds["risk_preds"]),
            np.array(test_preds["risk_probs"]),
        )
        logger.info(f"Risk prediction: {risk_metrics}")

    logger.info(f"Fine-tuning complete. Model saved to {args.save_path}")


if __name__ == "__main__":
    main()
