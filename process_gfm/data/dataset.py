"""
PyTorch Geometric dataset for ProcessGFM.

Generates prefix subgraphs from event logs for training and evaluation.
Each sample is a HeteroData prefix subgraph G_{i,k} — Eq. (10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
from torch.utils.data import Dataset
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader as PyGDataLoader

from .event_log import EventLog
from .graph_builder import HeteroEventGraphBuilder


@dataclass
class PrefixSample:
    """Metadata for a single prefix sample."""
    case_idx: int
    prefix_len: int
    domain_id: int


class ProcessDataset(Dataset):
    """
    Generates prefix subgraphs from an EventLog.

    For each trace c_i of length n_i, prefixes π_{i,k} for k=1..n_i-1
    are generated (Section 5).
    """

    def __init__(
        self,
        log: EventLog,
        graph_builder: HeteroEventGraphBuilder,
        domain_id: int = 0,
        max_prefix_len: int = 100,
    ):
        super().__init__()
        self.log = log
        self.graph_builder = graph_builder
        self.domain_id = domain_id
        self.max_prefix_len = max_prefix_len

        # Pre-compute all valid (case_idx, prefix_len) pairs
        self.samples: List[PrefixSample] = []
        for case_idx, trace in enumerate(log.traces):
            max_k = min(trace.length - 1, max_prefix_len)
            for k in range(1, max_k + 1):
                self.samples.append(
                    PrefixSample(case_idx=case_idx, prefix_len=k, domain_id=domain_id)
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> HeteroData:
        sample = self.samples[idx]
        trace = self.log.traces[sample.case_idx]
        data = self.graph_builder.build_prefix_subgraph(
            trace=trace,
            prefix_len=sample.prefix_len,
            domain_id=self.domain_id,
        )
        return data

    @staticmethod
    def create_dataloader(
        dataset: "ProcessDataset",
        batch_size: int = 64,
        shuffle: bool = True,
        num_workers: int = 0,
    ) -> PyGDataLoader:
        """Create a PyG DataLoader with proper batching for HeteroData."""
        return PyGDataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            follow_batch=[],  # HeteroData auto-batching
        )


class MultiLogDataset(Dataset):
    """
    Combines multiple ProcessDatasets (from different logs) for pretraining.

    This supports multi-log pretraining as described in Section 4.2 — Eq. (14).
    """

    def __init__(self, datasets: List[ProcessDataset]):
        super().__init__()
        self.datasets = datasets
        # Build cumulative index for O(1) lookup
        self._cumulative = []
        total = 0
        for ds in datasets:
            total += len(ds)
            self._cumulative.append(total)

    def __len__(self) -> int:
        return self._cumulative[-1] if self._cumulative else 0

    def __getitem__(self, idx: int) -> HeteroData:
        # Find which sub-dataset this index belongs to
        for ds_idx, cum in enumerate(self._cumulative):
            if idx < cum:
                local_idx = idx - (self._cumulative[ds_idx - 1] if ds_idx > 0 else 0)
                return self.datasets[ds_idx][local_idx]
        raise IndexError(f"Index {idx} out of range")
