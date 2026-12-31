"""Bounded online causal subsequence DTW with turn-gated IMU cross-checking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .contracts import MotionSummary, TurnEvent
from .memory_graph import KeyframeNode


@dataclass
class DtwParams:
    history_frames: int = 8
    local_radius_nodes: int = 10
    max_advance_nodes: int = 3
    stay_or_skip_penalty: float = 0.015
    relocalize_gap_s: float = 1.5
    relocalize_sim_floor: float = 0.52
    warmup_frames: int = 3
    turn_mismatch_weight: float = 0.25
    turn_match_weight: float = 0.15
    lookahead_min_nodes: int = 2
    lookahead_max_nodes: int = 4


@dataclass
class MatchEstimate:
    best_node_id: int | None
    matched_edge_id: str | None
    best_similarity: float
    second_best_similarity: float
    margin: float
    progress_percent: int
    is_warming_up: bool
    turn_conflict: bool
    at_turn_tag: str
    lookahead_turn_tag: str
    at_goal: bool


def _turn_cost(query_turn: TurnEvent, node_turn: str) -> tuple[float, float, bool]:
    """Return (cost_0_to_1, imu_weight, is_conflict).
    Zero weight when walking straight so belt bounce never hurts visual accuracy!
    """
    if query_turn == TurnEvent.NONE and node_turn == TurnEvent.NONE.value:
        return 0.0, 0.0, False
    if query_turn == TurnEvent.NONE or node_turn == TurnEvent.NONE.value:
        return 0.4, 0.0, False
    if query_turn.value == node_turn:
        return 0.0, 0.15, False
    # Opposite turn (e.g. LEFT vs RIGHT) or TURNAROUND mismatch
    return 1.0, 0.25, True


class OnlineCausalDtw:
    def __init__(
        self,
        nodes: list[KeyframeNode],
        embeddings: np.ndarray,
        params: DtwParams | None = None,
    ) -> None:
        if len(nodes) == 0 or len(embeddings) != len(nodes):
            raise ValueError("OnlineCausalDtw requires non-empty aligned nodes & embeddings")
        self.nodes = nodes
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.p = params or DtwParams()
        self._history: deque[tuple[np.ndarray, TurnEvent, int]] = deque(maxlen=self.p.history_frames)
        self._last_node_idx: int | None = None
        self._last_ts_ns: int | None = None
        self._frames_since_reset = 0

    def reset(self) -> None:
        self._history.clear()
        self._last_node_idx = None
        self._last_ts_ns = None
        self._frames_since_reset = 0

    def update(self, embedding: np.ndarray, motion: MotionSummary, timestamp_ns: int) -> MatchEstimate:
        # Automatic relocalization reset on long packet gap
        if self._last_ts_ns is not None and (timestamp_ns - self._last_ts_ns) / 1e9 > self.p.relocalize_gap_s:
            self.reset()
        self._last_ts_ns = timestamp_ns
        self._history.append((embedding, motion.turn_event, timestamp_ns))
        self._frames_since_reset += 1

        n_ref = len(self.nodes)
        q_len = len(self._history)

        # Candidate range: global during warmup/relocalization, local neighborhood once locked
        if self._last_node_idx is None or self._frames_since_reset <= self.p.warmup_frames:
            cand_start, cand_end = 0, n_ref
        else:
            cand_start = max(0, self._last_node_idx - 2)
            cand_end = min(n_ref, self._last_node_idx + self.p.local_radius_nodes + 1)

        # Compute per-step local cost matrix over candidate slice
        cand_embs = self.embeddings[cand_start:cand_end]
        n_cand = len(cand_embs)
        cost = np.zeros((q_len, n_cand), dtype=np.float32)
        latest_sims = np.zeros(n_cand, dtype=np.float32)

        for t, (q_emb, q_turn, _) in enumerate(self._history):
            sims = cand_embs @ q_emb  # unit-normalized dot product == cosine similarity
            if t == q_len - 1:
                latest_sims = sims
            vis_cost = np.clip((1.0 - sims) * 0.5, 0.0, 1.0)
            if q_turn != TurnEvent.NONE:
                for j in range(n_cand):
                    tc, w, _ = _turn_cost(q_turn, self.nodes[cand_start + j].turn_tag)
                    if w > 0.0:
                        wt = self.p.turn_mismatch_weight if tc > 0.5 else self.p.turn_match_weight
                        vis_cost[j] = (1.0 - wt) * vis_cost[j] + wt * tc
            cost[t] = vis_cost

        # Subsequence DP: open-start (row 0 = local cost), open-end (pick best column at final row)
        dp = np.full((q_len, n_cand), np.inf, dtype=np.float32)
        dp[0] = cost[0]
        for t in range(1, q_len):
            for j in range(n_cand):
                best_prev = dp[t - 1, j] + self.p.stay_or_skip_penalty  # stay
                for step in range(1, self.p.max_advance_nodes + 1):
                    if j - step >= 0:
                        pen = 0.0 if step == 1 else self.p.stay_or_skip_penalty * (step - 1)
                        val = dp[t - 1, j - step] + pen
                        if val < best_prev:
                            best_prev = val
                dp[t, j] = cost[t, j] + best_prev

        final_scores = dp[-1] / float(q_len)
        best_local = int(np.argmin(final_scores))
        best_idx = cand_start + best_local
        best_sim = float(latest_sims[best_local])

        # Compute margin against best non-neighbor candidate on entire reference for honesty
        full_sims = self.embeddings @ embedding
        non_neighbor_mask = np.abs(np.arange(n_ref) - best_idx) > 2
        if np.any(non_neighbor_mask):
            second_best_sim = float(np.max(full_sims[non_neighbor_mask]))
        else:
            second_best_sim = -1.0
        margin = best_sim - second_best_sim

        # Widen search next tick if visual similarity dropped below floor
        if best_sim < self.p.relocalize_sim_floor:
            self._last_node_idx = None
        else:
            self._last_node_idx = best_idx

        # Turn conflict check against matched node
        matched_node = self.nodes[best_idx]
        _, _, turn_conflict = _turn_cost(motion.turn_event, matched_node.turn_tag)

        # Look ahead 2..4 nodes for upcoming turn
        lookahead_turn = TurnEvent.NONE.value
        for offset in range(self.p.lookahead_min_nodes, self.p.lookahead_max_nodes + 1):
            if best_idx + offset < n_ref:
                tt = self.nodes[best_idx + offset].turn_tag
                if tt in (TurnEvent.LEFT.value, TurnEvent.RIGHT.value):
                    lookahead_turn = tt
                    break

        progress = int(round(100.0 * best_idx / max(1, n_ref - 1)))
        return MatchEstimate(
            best_node_id=matched_node.node_id,
            matched_edge_id=matched_node.edge_id,
            best_similarity=round(best_sim, 4),
            second_best_similarity=round(second_best_sim, 4),
            margin=round(margin, 4),
            progress_percent=progress,
            is_warming_up=self._frames_since_reset < self.p.warmup_frames,
            turn_conflict=turn_conflict,
            at_turn_tag=matched_node.turn_tag,
            lookahead_turn_tag=lookahead_turn,
            at_goal=best_idx >= n_ref - 1,
        )
