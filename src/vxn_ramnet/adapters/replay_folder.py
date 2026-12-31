"""Offline replay adapter for saved VXN-RAMNet session folders."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

import numpy as np

from ..contracts import SensorPacket


def load_replay_embeddings(session_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(Path(session_dir) / "embeddings_query.npz")
    return data["embeddings"].astype(np.float32), data["frame_ids"].astype(np.int64)


def iter_replay_packets(session_dir: str | Path) -> Iterator[tuple[SensorPacket, np.ndarray | None]]:
    """Yield (SensorPacket, precomputed_embedding) from a saved session folder."""
    sdir = Path(session_dir)
    emb_map: dict[int, np.ndarray] = {}
    emb_path = sdir / "embeddings_query.npz"
    if emb_path.exists():
        embs, fids = load_replay_embeddings(sdir)
        for fid, vec in zip(fids, embs):
            emb_map[int(fid)] = vec

    imu_rows: list[list[float]] = []
    imu_path = sdir / "imu_rows.csv"
    if imu_path.exists():
        with imu_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                imu_rows.append([
                    int(float(r["sample_id"])),
                    int(float(r["pi_ns"])),
                    float(r["ax"]), float(r["ay"]), float(r["az"]),
                    float(r["gx"]), float(r["gy"]), float(r["gz"]),
                ])

    imu_cursor = 0
    with (sdir / "frames_index.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pi_ns = int(r["pi_ns"])
            seq = int(r["sequence"])
            fid = int(r["frame_id"]) if r["frame_id"] != "" else None
            batch = []
            while imu_cursor < len(imu_rows) and imu_rows[imu_cursor][1] <= pi_ns:
                batch.append(imu_rows[imu_cursor])
                imu_cursor += 1
            jpeg = b""
            if fid is not None:
                jp = sdir / "frames" / f"frame_{fid:06d}.jpg"
                if jp.exists():
                    jpeg = jp.read_bytes()
            pkt = SensorPacket(
                session_id=sdir.name,
                sequence=seq,
                pi_timestamp_ns=pi_ns,
                receiver_timestamp_ns=pi_ns,
                imu_rows=batch,
                jpeg_bytes=jpeg,
                frame_id=fid,
                calibrated=True,
            )
            yield pkt, (emb_map.get(fid) if fid is not None else None)
