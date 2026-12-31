"""Adaptive Route Memory Graph (supports arbitrary turns + forward/reverse edges)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .contracts import DirectionMode, MotionState, MotionSummary, TurnEvent


@dataclass
class KeyframeNode:
    node_id: int
    edge_id: str
    direction: str
    turn_tag: str
    motion_state: str
    accum_yaw_deg: float
    gravity_unit: tuple[float, float, float]
    timestamp_ns: int
    source_frame_id: int | None


@dataclass
class MemoryParams:
    keyframe_similarity_threshold: float = 0.85
    keyframe_yaw_delta_deg: float = 25.0
    min_nodes_to_save: int = 3


class RouteMemoryGraph:
    """Stores compact float16 landmarks + metadata for forward and/or reverse edges."""

    def __init__(
        self,
        route_id: str,
        model_sha256: str,
        nodes: list[KeyframeNode] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.route_id = route_id
        self.model_sha256 = model_sha256
        self.nodes: list[KeyframeNode] = nodes or []
        self.embeddings: np.ndarray = (
            np.asarray(embeddings, dtype=np.float32)
            if embeddings is not None
            else np.empty((0, 0), dtype=np.float32)
        )

    def edge_nodes(self, direction: DirectionMode | str) -> tuple[list[KeyframeNode], np.ndarray]:
        d = direction.value if isinstance(direction, DirectionMode) else direction
        idx = [i for i, n in enumerate(self.nodes) if n.direction == d]
        if not idx:
            return [], np.empty((0, 0), dtype=np.float32)
        return [self.nodes[i] for i in idx], self.embeddings[idx]

    def save(self, root: str | Path) -> Path:
        out_dir = Path(root) / self.route_id
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": "1.0.0",
            "route_id": self.route_id,
            "model_sha256": self.model_sha256,
            "total_nodes": len(self.nodes),
            "directions": sorted({n.direction for n in self.nodes}),
            "embedding_dim": int(self.embeddings.shape[1]) if self.embeddings.size else 0,
            "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (out_dir / "nodes.json").write_text(
            json.dumps([asdict(n) for n in self.nodes], indent=2) + "\n",
            encoding="utf-8",
        )
        np.savez_compressed(out_dir / "embeddings.npz", embeddings=self.embeddings.astype(np.float16))
        return out_dir

    @classmethod
    def load(cls, route_dir: str | Path, expected_model_sha256: str | None = None) -> "RouteMemoryGraph":
        d = Path(route_dir)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        sha = str(manifest["model_sha256"])
        if expected_model_sha256 and sha != expected_model_sha256:
            raise RuntimeError(
                f"Route '{manifest['route_id']}' was built with a different model "
                f"({sha[:10]} != {expected_model_sha256[:10]}). Re-teach route or use matching model."
            )
        raw_nodes = json.loads((d / "nodes.json").read_text(encoding="utf-8"))
        nodes = [
            KeyframeNode(
                node_id=int(n["node_id"]),
                edge_id=str(n["edge_id"]),
                direction=str(n["direction"]),
                turn_tag=str(n["turn_tag"]),
                motion_state=str(n["motion_state"]),
                accum_yaw_deg=float(n["accum_yaw_deg"]),
                gravity_unit=tuple(float(x) for x in n["gravity_unit"]),  # type: ignore[arg-type]
                timestamp_ns=int(n["timestamp_ns"]),
                source_frame_id=n.get("source_frame_id"),
            )
            for n in raw_nodes
        ]
        emb = np.load(d / "embeddings.npz")["embeddings"].astype(np.float32)
        if len(nodes) != len(emb):
            raise ValueError("Route nodes.json and embeddings.npz length mismatch")
        return cls(str(manifest["route_id"]), sha, nodes, emb)


class AdaptiveRouteBuilder:
    """Decides when to add a new landmark keyframe during Learning Mode."""

    def __init__(
        self,
        route_id: str,
        direction: DirectionMode,
        model_sha256: str,
        params: MemoryParams | None = None,
        existing: RouteMemoryGraph | None = None,
    ) -> None:
        self.route_id = route_id
        self.direction = direction
        self.edge_id = f"{direction.value}_0"
        self.model_sha256 = model_sha256
        self.p = params or MemoryParams()
        # Preserve other direction if adding reverse edge to an existing route
        kept_nodes: list[KeyframeNode] = []
        kept_embs: list[np.ndarray] = []
        if existing is not None:
            for i, n in enumerate(existing.nodes):
                if n.direction != direction.value:
                    kept_nodes.append(n)
                    kept_embs.append(existing.embeddings[i])
        self._nodes: list[KeyframeNode] = kept_nodes
        self._embs: list[np.ndarray] = kept_embs
        self._last_added_emb: np.ndarray | None = None
        self._last_motion: MotionState | None = None

    def consider(
        self,
        embedding: np.ndarray,
        motion: MotionSummary,
        timestamp_ns: int,
        frame_id: int | None,
        accum_yaw_deg: float,
    ) -> tuple[bool, str]:
        reason = ""
        if self._last_added_emb is None:
            reason = "start_landmark"
        else:
            sim = float(np.dot(embedding, self._last_added_emb))
            if sim < self.p.keyframe_similarity_threshold:
                reason = f"visual_change(sim={sim:.3f})"
            elif abs(accum_yaw_deg) >= self.p.keyframe_yaw_delta_deg:
                reason = f"yaw_change({accum_yaw_deg:.1f}deg)"
            elif motion.turn_event != TurnEvent.NONE:
                reason = f"turn_event({motion.turn_event.value})"
            elif self._last_motion == MotionState.STOPPED and motion.motion_state == MotionState.WALKING:
                reason = "resume_walking"

        self._last_motion = motion.motion_state
        if not reason:
            return False, "skipped_redundant"

        node_id = len([n for n in self._nodes if n.direction == self.direction.value])
        self._nodes.append(
            KeyframeNode(
                node_id=node_id,
                edge_id=self.edge_id,
                direction=self.direction.value,
                turn_tag=motion.turn_event.value,
                motion_state=motion.motion_state.value,
                accum_yaw_deg=round(accum_yaw_deg, 2),
                gravity_unit=motion.gravity_unit,
                timestamp_ns=timestamp_ns,
                source_frame_id=frame_id,
            )
        )
        self._embs.append(embedding.astype(np.float32))
        self._last_added_emb = embedding
        return True, reason

    def build(self) -> RouteMemoryGraph:
        dir_count = len([n for n in self._nodes if n.direction == self.direction.value])
        if dir_count < self.p.min_nodes_to_save:
            raise ValueError(f"Too few landmarks saved ({dir_count} < {self.p.min_nodes_to_save})")
        matrix = np.vstack(self._embs).astype(np.float32)
        return RouteMemoryGraph(self.route_id, self.model_sha256, list(self._nodes), matrix)
