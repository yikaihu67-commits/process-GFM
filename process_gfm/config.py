"""
Configuration and hyperparameters for ProcessGFM.

Default values follow Table 3 and Section 5 of the paper:
- Hidden dim: 128, Layers: 8, Dropout: 0.2
- Pretraining loss weights: λ_mask=1.0, λ_ord=0.5, λ_out=0.5
- Task weights: μ_act=1.0, μ_time=1.0, μ_risk=1.0
- Domain alignment strength: λ_dom=0.5
- Max prefix length: 100
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """Architecture hyperparameters."""
    hidden_dim: int = 128
    num_layers: int = 8
    num_heads: int = 4
    dropout: float = 0.2
    edge_dim: int = 32
    # Type-specific embedding dims before projection
    event_raw_dim: int = 64
    case_raw_dim: int = 32
    resource_raw_dim: int = 32


@dataclass
class PretrainConfig:
    """Self-supervised pretraining hyperparameters."""
    mask_ratio: float = 0.15
    lambda_mask: float = 1.0
    lambda_ord: float = 0.5
    lambda_out: float = 0.5
    lr_backbone: float = 5e-4
    lr_head: float = 1e-3
    epochs: int = 50
    batch_size: int = 64
    patience: int = 10  # early stopping


@dataclass
class FinetuneConfig:
    """Multi-task fine-tuning hyperparameters."""
    mu_act: float = 1.0
    mu_time: float = 1.0
    mu_risk: float = 1.0
    lambda_dom: float = 0.5
    lr_backbone: float = 5e-4
    lr_head: float = 1e-3
    lr_domain: float = 5e-4
    epochs: int = 100
    batch_size: int = 64
    patience: int = 15
    max_prefix_len: int = 100
    grad_clip: float = 1.0


@dataclass
class DataConfig:
    """Data processing configuration."""
    max_prefix_len: int = 100
    org_time_window: float = 48.0  # Δ in hours for organisational edges
    risk_percentile: float = 0.80  # 80th percentile for risk labels
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2


@dataclass
class ProcessGFMConfig:
    """Top-level configuration aggregating all sub-configs."""
    model: ModelConfig = field(default_factory=ModelConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    data: DataConfig = field(default_factory=DataConfig)
    # Dataset-level meta
    num_activities: int = 42  # max across logs; set per-dataset
    num_resources: int = 350
    num_domains: int = 4      # number of event logs for domain alignment
    device: str = "cuda"
    seed: int = 42
