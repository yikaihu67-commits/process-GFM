"""
Pretraining entry point for ProcessGFM.

Usage:
    python -m process_gfm.pretrain \
        --logs data/bpi2012.csv data/bpi2017.csv data/bpi2019.csv data/hospital.csv \
        --epochs 50 \
        --batch_size 64 \
        --save_path checkpoints/pretrained.pt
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
from .data.dataset import ProcessDataset, MultiLogDataset
from .models.process_gfm import ProcessGFM
from .training.pretraining import PretrainEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="ProcessGFM Pretraining")
    parser.add_argument("--logs", nargs="+", required=True, help="CSV event log paths")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save_path", type=str, default="checkpoints/pretrained.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    config = ProcessGFMConfig()

    # ------------------------------------------------------------------
    # Load event logs
    # ------------------------------------------------------------------
    logs: list[EventLog] = []
    for path in args.logs:
        logger.info(f"Loading {path}...")
        log = EventLog.from_csv(path, name=Path(path).stem)
        log.assign_risk_labels()
        logs.append(log)
        logger.info(f"  {log}")

    # ------------------------------------------------------------------
    # Build graph builder with unified vocabulary
    # ------------------------------------------------------------------
    graph_builder = HeteroEventGraphBuilder.from_logs(logs)
    logger.info(
        f"Vocabulary: {graph_builder.num_activities} activities, "
        f"{graph_builder.num_resources} resources"
    )

    # ------------------------------------------------------------------
    # Create datasets (multi-log) — Eq. (14)
    # ------------------------------------------------------------------
    all_train_datasets = []
    all_val_datasets = []

    for domain_id, log in enumerate(logs):
        train_log, val_log, _ = log.split(
            train_ratio=config.data.train_ratio,
            val_ratio=config.data.val_ratio,
            seed=args.seed,
        )
        all_train_datasets.append(
            ProcessDataset(train_log, graph_builder, domain_id, config.data.max_prefix_len)
        )
        all_val_datasets.append(
            ProcessDataset(val_log, graph_builder, domain_id, config.data.max_prefix_len)
        )

    train_dataset = MultiLogDataset(all_train_datasets)
    val_dataset = MultiLogDataset(all_val_datasets)

    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = PyGDataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = PyGDataLoader(val_dataset, batch_size=args.batch_size)

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    model = ProcessGFM(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=config.model.num_heads,
        edge_dim=config.model.edge_dim,
        num_activities=graph_builder.num_activities,
        num_resources=graph_builder.num_resources,
        num_domains=len(logs),
        attr_dim=graph_builder.attr_dim,
        dropout=config.model.dropout,
    )

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params / 1e6:.1f}M")

    # ------------------------------------------------------------------
    # Pretrain
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    engine = PretrainEngine(
        model=model,
        mask_ratio=config.pretrain.mask_ratio,
        mask_token_id=graph_builder.mask_token_id,
        lr_backbone=args.lr,
        lr_head=config.pretrain.lr_head,
        lambda_mask=config.pretrain.lambda_mask,
        lambda_ord=config.pretrain.lambda_ord,
        lambda_out=config.pretrain.lambda_out,
        device=args.device,
    )

    logger.info("Starting pretraining...")
    history = engine.pretrain(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        patience=config.pretrain.patience,
        save_path=args.save_path,
    )

    logger.info(f"Pretraining complete. Best model saved to {args.save_path}")


if __name__ == "__main__":
    main()
