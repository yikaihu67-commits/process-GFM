"""
Event log data structures.

An event log L = {c_1, ..., c_N} consists of traces (cases).
Each trace c_i = (e_{i,1}, ..., e_{i,n_i}) is a sequence of events.
Each event e = (activity, timestamp, resource, attributes) — Eq. (3).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Event:
    """A single event instance within a trace — Eq. (3)."""
    activity: str                     # a(e): activity label
    timestamp: float                  # t(e): unix timestamp (seconds)
    resource: str                     # r(e): resource identifier
    attributes: Dict[str, float] = field(default_factory=dict)  # x(e) ∈ R^{d_attr}

    @property
    def attr_vector(self) -> np.ndarray:
        """Return attributes as a fixed-length float vector."""
        return np.array(list(self.attributes.values()), dtype=np.float32)


@dataclass
class Trace:
    """A single process instance (case) — Eq. (2)."""
    case_id: str
    events: List[Event] = field(default_factory=list)
    risk_label: Optional[int] = None  # y^risk ∈ {0, 1}, set after loading

    @property
    def length(self) -> int:
        return len(self.events)

    @property
    def duration(self) -> float:
        """Total case duration in hours."""
        if self.length < 2:
            return 0.0
        return (self.events[-1].timestamp - self.events[0].timestamp) / 3600.0

    @property
    def activities(self) -> List[str]:
        return [e.activity for e in self.events]

    @property
    def resources(self) -> List[str]:
        return [e.resource for e in self.events]


class EventLog:
    """
    Collection of traces constituting an event log — Eq. (1).

    L = {c_1, c_2, ..., c_N}
    """

    def __init__(self, name: str, traces: Optional[List[Trace]] = None):
        self.name = name
        self.traces: List[Trace] = traces or []

    # ------------------------------------------------------------------
    # Catalogue helpers
    # ------------------------------------------------------------------
    @property
    def activity_set(self) -> List[str]:
        """Sorted unique activity labels across all traces."""
        acts = set()
        for trace in self.traces:
            acts.update(trace.activities)
        return sorted(acts)

    @property
    def resource_set(self) -> List[str]:
        """Sorted unique resource identifiers."""
        res = set()
        for trace in self.traces:
            res.update(trace.resources)
        return sorted(res)

    @property
    def num_cases(self) -> int:
        return len(self.traces)

    @property
    def num_events(self) -> int:
        return sum(t.length for t in self.traces)

    # ------------------------------------------------------------------
    # Risk label assignment — Section 5 (80th percentile)
    # ------------------------------------------------------------------
    def assign_risk_labels(self, percentile: float = 0.80) -> None:
        """
        Cases exceeding the `percentile`-th duration are labelled high-risk (1).
        """
        durations = np.array([t.duration for t in self.traces])
        threshold = np.percentile(durations, percentile * 100)
        for trace in self.traces:
            trace.risk_label = int(trace.duration > threshold)

    # ------------------------------------------------------------------
    # I/O: CSV loading (typical XES-export format)
    # ------------------------------------------------------------------
    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        name: str = "log",
        case_col: str = "case:concept:name",
        activity_col: str = "concept:name",
        timestamp_col: str = "time:timestamp",
        resource_col: str = "org:resource",
        extra_cols: Optional[List[str]] = None,
        timestamp_format: Optional[str] = None,
    ) -> "EventLog":
        """Load an event log from a CSV file (standard PM column names)."""
        path = Path(path)
        traces_dict: Dict[str, Trace] = {}

        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cid = row[case_col]
                if cid not in traces_dict:
                    traces_dict[cid] = Trace(case_id=cid)

                # Parse timestamp
                ts_raw = row[timestamp_col]
                if timestamp_format:
                    ts = datetime.strptime(ts_raw, timestamp_format).timestamp()
                else:
                    ts = datetime.fromisoformat(ts_raw).timestamp()

                attrs = {}
                if extra_cols:
                    for col in extra_cols:
                        try:
                            attrs[col] = float(row.get(col, 0))
                        except (ValueError, TypeError):
                            attrs[col] = 0.0

                event = Event(
                    activity=row[activity_col],
                    timestamp=ts,
                    resource=row.get(resource_col, "UNKNOWN"),
                    attributes=attrs,
                )
                traces_dict[cid].events.append(event)

        # Sort events within each trace by timestamp
        for trace in traces_dict.values():
            trace.events.sort(key=lambda e: e.timestamp)

        return cls(name=name, traces=list(traces_dict.values()))

    # ------------------------------------------------------------------
    # Train / val / test split — Section 5 (70/10/20)
    # ------------------------------------------------------------------
    def split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.1,
        seed: int = 42,
    ) -> tuple["EventLog", "EventLog", "EventLog"]:
        """Temporal-aware case-level split."""
        rng = np.random.RandomState(seed)
        indices = rng.permutation(len(self.traces))
        n = len(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_traces = [self.traces[i] for i in indices[:n_train]]
        val_traces = [self.traces[i] for i in indices[n_train : n_train + n_val]]
        test_traces = [self.traces[i] for i in indices[n_train + n_val :]]

        return (
            EventLog(f"{self.name}_train", train_traces),
            EventLog(f"{self.name}_val", val_traces),
            EventLog(f"{self.name}_test", test_traces),
        )

    def __repr__(self) -> str:
        return (
            f"EventLog(name={self.name!r}, cases={self.num_cases}, "
            f"events={self.num_events}, activities={len(self.activity_set)})"
        )
