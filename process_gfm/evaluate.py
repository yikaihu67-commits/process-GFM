"""
Evaluation entry point for ProcessGFM.

Supports:
  1. In-domain evaluation on a single log
  2. Cross-log transfer (zero-shot) — Section 6.4

Usage:
    python -m process_gfm.evaluate \
        --log data/bpi2017.csv \
        --checkpoint checkpoints/finetuned_bpi2017.pt

    # Cross-log transfer
    python -m process_gfm.evaluate \
        --log data/bpi2019.csv \
        --vocab_logs data/bpi2012.csv data/bpi2017.csv data/bpi2019.csv \
        --checkpoint checkpoints/finetuned_bpi2017.pt
"""

import argparse
import json
import logging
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


def evaluate_model(
    model: ProcessGFM,
    test_loader: PyGDataLoader,
    device: str,
) -> dict:
    """Run full evaluation and return all metrics."""
    engine = FinetuneEngine(model=model, device=device)
    test_losses, test_preds = engine.validate(test_loader)

    results = {"losses": test_losses}

    if test_preds["act_targets"]:
        results["activity"] = compute_metrics(
            "activity",
            np.array(test_preds["act_targets"]),
            np.array(test_preds["act_preds"]),
        )

    if test_preds["time_targets"]:
        results["time"] = compute_metrics(
            "time",
            np.array(test_preds["time_targets"]),
            np.array(test_preds["time_preds"]),
        )

    if test_preds["risk_targets"]:
        results["risk"] = compute_metrics(
            "risk",
            np.array(test_preds["risk_targets"]),
            np.array(test_preds["risk_preds"]),
            np.array(test_preds["risk_probs"]),
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="ProcessGFM Evaluation")
    parser.add_argument("--log", type=str, required=True, help="Test log CSV path")
    parser.add_argument("--vocab_logs", nargs="*", default=[], help="Additional logs for shared vocabulary")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--output", type=str, default="", help="JSON output path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    config = ProcessGFMConfig()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    logger.info(f"Loading test log: {args.log}")
    target_log = EventLog.from_csv(args.log, name=Path(args.log).stem)
    target_log.assign_risk_labels()
    logger.info(f"  {target_log}")

    all_logs = [target_log]
    for path in args.vocab_logs:
        if path != args.log:
            extra = EventLog.from_csv(path, name=Path(path).stem)
            all_logs.append(extra)

    graph_builder = HeteroEventGraphBuilder.from_logs(all_logs)

    # Use only test split
    _, _, test_log = target_log.split(seed=args.seed)
    test_ds = ProcessDataset(test_log, graph_builder, domain_id=0, max_prefix_len=config.data.max_prefix_len)
    test_loader = PyGDataLoader(test_ds, batch_size=args.batch_size)

    logger.info(f"Test samples: {len(test_ds)}")

    # ------------------------------------------------------------------
    # Build model and load checkpoint
    # ------------------------------------------------------------------
    model = ProcessGFM(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=config.model.num_heads,
        edge_dim=config.model.edge_dim,
        num_activities=graph_builder.num_activities,
        num_resources=graph_builder.num_resources,
        num_domains=len(all_logs),
        attr_dim=graph_builder.attr_dim,
        dropout=config.model.dropout,
    )

    logger.info(f"Loading checkpoint: {args.checkpoint}")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=False)

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------
    results = evaluate_model(model, test_loader, args.device)

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)

    if "activity" in results:
        m = results["activity"]
        logger.info(f"Next-Activity  | Acc: {m['accuracy']*100:.1f}%  Macro-F1: {m['macro_f1']*100:.1f}%")

    if "time" in results:
        m = results["time"]
        logger.info(f"Remaining Time | MAE: {m['mae_days']:.2f} days  RMSE: {m['rmse_days']:.2f} days  R²: {m['r2']:.3f}")

    if "risk" in results:
        m = results["risk"]
        logger.info(f"Risk           | AUC: {m['auc']:.3f}  F1: {m['f1']*100:.1f}%  P@10%%Recall: {m['p_at_10_recall']*100:.1f}%")

    # Save to JSON if requested
    if args.output:
        def to_serializable(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        serializable = json.loads(json.dumps(results, default=to_serializable))
        with open(args.output, "w") as f:
            json.dump(serializable, f, indent=2)
        logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
