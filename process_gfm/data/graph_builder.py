"""
Heterogeneous Event Graph Construction — Section 3, Eqs. (7)–(9).

Builds a heterogeneous graph G = (V, E, φ, ψ) with:
  - Node types: event (V_ev), case (V_case), resource (V_res)
  - Edge types: control-flow (E_cf), case-membership (E_case),
                resource-assignment (E_res), organisational (E_org)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import HeteroData

from .event_log import EventLog, Trace


# Symbolic constants for node / edge types
NODE_EVENT = "event"
NODE_CASE = "case"
NODE_RESOURCE = "resource"

EDGE_CF = "control_flow"           # successive events within a trace
EDGE_CASE = "case_membership"      # event → case
EDGE_RES = "resource_assignment"   # event → resource
EDGE_ORG = "organisational"        # resource ↔ resource (same case, Δ window)


class HeteroEventGraphBuilder:
    """
    Converts an EventLog into a PyG HeteroData object.

    Implements the trace-to-graph construction of Example 1 (Section 3).
    """

    def __init__(
        self,
        activity_vocab: Dict[str, int],
        resource_vocab: Dict[str, int],
        org_time_window_hours: float = 48.0,
        attr_dim: int = 0,
    ):
        self.activity_vocab = activity_vocab
        self.resource_vocab = resource_vocab
        self.org_time_window = org_time_window_hours * 3600.0  # convert to seconds
        self.attr_dim = attr_dim

        # Special tokens
        self.mask_token_id = len(activity_vocab)  # for masked activity reconstruction
        self.pad_token_id = len(activity_vocab) + 1

    @classmethod
    def from_logs(cls, logs: List[EventLog], **kwargs) -> "HeteroEventGraphBuilder":
        """Build vocabularies from multiple event logs."""
        all_activities = set()
        all_resources = set()
        attr_dim = 0
        for log in logs:
            all_activities.update(log.activity_set)
            all_resources.update(log.resource_set)
            # Infer attr dim from the first event with attributes
            for trace in log.traces:
                for event in trace.events:
                    if event.attributes:
                        attr_dim = max(attr_dim, len(event.attributes))

        activity_vocab = {a: i for i, a in enumerate(sorted(all_activities))}
        resource_vocab = {r: i for i, r in enumerate(sorted(all_resources))}

        return cls(
            activity_vocab=activity_vocab,
            resource_vocab=resource_vocab,
            attr_dim=attr_dim,
            **kwargs,
        )

    @property
    def num_activities(self) -> int:
        return len(self.activity_vocab)

    @property
    def vocab_size(self) -> int:
        """Activity vocab + mask + pad tokens."""
        return len(self.activity_vocab) + 2

    @property
    def num_resources(self) -> int:
        return len(self.resource_vocab)

    # ------------------------------------------------------------------
    # Core: build heterogeneous graph for a single log
    # ------------------------------------------------------------------
    def build_graph(self, log: EventLog, domain_id: int = 0) -> HeteroData:
        """
        Build the full heterogeneous event graph for an entire log.

        Returns a PyG HeteroData with all node / edge types populated.
        """
        data = HeteroData()

        # Global indexing
        event_features = []
        case_features = []
        resource_set_in_log = set()

        # Mappings: (case_id, event_idx) → global event node index
        event_node_map: Dict[Tuple[str, int], int] = {}
        case_node_map: Dict[str, int] = {}

        # Edge lists
        cf_src, cf_dst = [], []
        case_src, case_dst = [], []
        res_src, res_dst = [], []
        org_src, org_dst = [], []

        event_global_idx = 0
        case_global_idx = 0

        for trace in log.traces:
            cid = trace.case_id

            # --- Case node ---
            case_node_map[cid] = case_global_idx
            case_feat = self._make_case_features(trace)
            case_features.append(case_feat)
            case_global_idx += 1

            # Per-case resource tracking for organisational edges
            case_resources: List[Tuple[int, float]] = []  # (res_id, timestamp)

            for j, event in enumerate(trace.events):
                # --- Event node ---
                event_node_map[(cid, j)] = event_global_idx
                event_feat = self._make_event_features(event)
                event_features.append(event_feat)

                # --- Control-flow edges (E_cf): consecutive events ---
                if j > 0:
                    prev_idx = event_node_map[(cid, j - 1)]
                    cf_src.append(prev_idx)
                    cf_dst.append(event_global_idx)

                # --- Case membership edges (E_case): event → case ---
                case_src.append(event_global_idx)
                case_dst.append(case_node_map[cid])

                # --- Resource assignment edges (E_res): event → resource ---
                rid = self.resource_vocab.get(event.resource, 0)
                resource_set_in_log.add(rid)
                res_src.append(event_global_idx)
                res_dst.append(rid)

                case_resources.append((rid, event.timestamp))
                event_global_idx += 1

            # --- Organisational edges (E_org): resources co-occurring in Δ window ---
            for i_r, (rid_a, ts_a) in enumerate(case_resources):
                for j_r in range(i_r + 1, len(case_resources)):
                    rid_b, ts_b = case_resources[j_r]
                    if rid_a != rid_b and abs(ts_b - ts_a) <= self.org_time_window:
                        org_src.append(rid_a)
                        org_dst.append(rid_b)
                        org_src.append(rid_b)
                        org_dst.append(rid_a)

        # ------------------------------------------------------------------
        # Populate HeteroData
        # ------------------------------------------------------------------

        # Node features
        data[NODE_EVENT].x = torch.stack(event_features)
        data[NODE_EVENT].num_nodes = len(event_features)

        data[NODE_CASE].x = torch.stack(case_features)
        data[NODE_CASE].num_nodes = len(case_features)

        # Resource nodes: one-hot or learnable embedding indices
        num_res = self.num_resources
        res_ids = torch.arange(num_res, dtype=torch.long)
        data[NODE_RESOURCE].x = res_ids
        data[NODE_RESOURCE].num_nodes = num_res

        # Edges
        def _to_edge_index(src, dst):
            if len(src) == 0:
                return torch.zeros((2, 0), dtype=torch.long)
            return torch.tensor([src, dst], dtype=torch.long)

        data[NODE_EVENT, EDGE_CF, NODE_EVENT].edge_index = _to_edge_index(cf_src, cf_dst)
        data[NODE_EVENT, EDGE_CASE, NODE_CASE].edge_index = _to_edge_index(case_src, case_dst)
        data[NODE_EVENT, EDGE_RES, NODE_RESOURCE].edge_index = _to_edge_index(res_src, res_dst)
        data[NODE_RESOURCE, EDGE_ORG, NODE_RESOURCE].edge_index = _to_edge_index(org_src, org_dst)

        # Store meta
        data.domain_id = domain_id

        return data

    # ------------------------------------------------------------------
    # Build prefix subgraph G_{i,k} — Eq. (10)
    # ------------------------------------------------------------------
    def build_prefix_subgraph(
        self,
        trace: Trace,
        prefix_len: int,
        case_node_idx: int = 0,
        domain_id: int = 0,
    ) -> HeteroData:
        """
        Build the induced prefix subgraph G_{i,k} for a single trace prefix.

        This is the main data unit for training — one sample per prefix.
        """
        data = HeteroData()
        k = min(prefix_len, trace.length - 1)

        # --- Event nodes for prefix ---
        event_features = []
        for j in range(k):
            event_features.append(self._make_event_features(trace.events[j]))

        data[NODE_EVENT].x = torch.stack(event_features) if event_features else torch.zeros(0, self._event_feat_dim)
        data[NODE_EVENT].num_nodes = k

        # --- Case node ---
        data[NODE_CASE].x = self._make_case_features(trace).unsqueeze(0)
        data[NODE_CASE].num_nodes = 1

        # --- Resource nodes used in this prefix ---
        prefix_resources = set()
        for j in range(k):
            prefix_resources.add(self.resource_vocab.get(trace.events[j].resource, 0))
        res_list = sorted(prefix_resources)
        res_local_map = {r: idx for idx, r in enumerate(res_list)}

        data[NODE_RESOURCE].x = torch.tensor(res_list, dtype=torch.long) if res_list else torch.zeros(0, dtype=torch.long)
        data[NODE_RESOURCE].num_nodes = len(res_list)

        # --- Control-flow edges ---
        cf_src, cf_dst = [], []
        for j in range(1, k):
            cf_src.append(j - 1)
            cf_dst.append(j)
        data[NODE_EVENT, EDGE_CF, NODE_EVENT].edge_index = self._to_ei(cf_src, cf_dst)

        # --- Case membership edges ---
        case_src = list(range(k))
        case_dst = [0] * k
        data[NODE_EVENT, EDGE_CASE, NODE_CASE].edge_index = self._to_ei(case_src, case_dst)

        # --- Resource assignment edges ---
        res_src, res_dst = [], []
        for j in range(k):
            rid = self.resource_vocab.get(trace.events[j].resource, 0)
            res_src.append(j)
            res_dst.append(res_local_map[rid])
        data[NODE_EVENT, EDGE_RES, NODE_RESOURCE].edge_index = self._to_ei(res_src, res_dst)

        # --- Organisational edges ---
        org_src, org_dst = [], []
        res_times: Dict[int, List[float]] = defaultdict(list)
        for j in range(k):
            rid = self.resource_vocab.get(trace.events[j].resource, 0)
            res_times[rid].append(trace.events[j].timestamp)
        res_ids = list(res_times.keys())
        for i_r in range(len(res_ids)):
            for j_r in range(i_r + 1, len(res_ids)):
                ra, rb = res_ids[i_r], res_ids[j_r]
                for ta in res_times[ra]:
                    for tb in res_times[rb]:
                        if abs(tb - ta) <= self.org_time_window:
                            la, lb = res_local_map[ra], res_local_map[rb]
                            org_src.extend([la, lb])
                            org_dst.extend([lb, la])
                            break
                    else:
                        continue
                    break
        data[NODE_RESOURCE, EDGE_ORG, NODE_RESOURCE].edge_index = self._to_ei(org_src, org_dst)

        # --- Labels ---
        # Next activity — Eq. (5)
        if k < trace.length:
            next_act = trace.events[k].activity
            data.y_act = torch.tensor(
                self.activity_vocab.get(next_act, 0), dtype=torch.long
            )
        # Remaining time in hours — Eq. (6)
        if k < trace.length:
            remaining = (trace.events[-1].timestamp - trace.events[k - 1].timestamp) / 3600.0
            data.y_time = torch.tensor(remaining, dtype=torch.float)
        # Risk label
        if trace.risk_label is not None:
            data.y_risk = torch.tensor(trace.risk_label, dtype=torch.float)

        data.domain_id = domain_id
        data.prefix_len = k

        return data

    # ------------------------------------------------------------------
    # Feature construction helpers
    # ------------------------------------------------------------------
    @property
    def _event_feat_dim(self) -> int:
        # activity_id (1) + timestamp_norm (1) + resource_id (1) + attr_dim
        return 3 + self.attr_dim

    def _make_event_features(self, event) -> torch.Tensor:
        """Raw feature vector for an event node."""
        act_id = self.activity_vocab.get(event.activity, 0)
        res_id = self.resource_vocab.get(event.resource, 0)
        feats = [float(act_id), event.timestamp, float(res_id)]
        if self.attr_dim > 0:
            attr = list(event.attributes.values())
            attr = attr[: self.attr_dim]
            attr += [0.0] * (self.attr_dim - len(attr))
            feats.extend(attr)
        return torch.tensor(feats, dtype=torch.float)

    def _make_case_features(self, trace: Trace) -> torch.Tensor:
        """Raw feature vector for a case node."""
        return torch.tensor(
            [float(trace.length), trace.duration],
            dtype=torch.float,
        )

    @staticmethod
    def _to_ei(src, dst) -> torch.Tensor:
        if len(src) == 0:
            return torch.zeros((2, 0), dtype=torch.long)
        return torch.tensor([src, dst], dtype=torch.long)
