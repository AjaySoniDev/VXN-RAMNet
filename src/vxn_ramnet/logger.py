"""Full replayable session logger (saves raw/cal IMU, frames index, actions & query embeddings)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from .contracts import QualityReport, SensorPacket, UserAction


class SessionLogger:
    def __init__(self, root: str | Path, session_id: str, meta: dict | None = None, save_jpegs: bool = False) -> None:
        self.dir = Path(root) / session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_jpegs = save_jpegs
        if save_jpegs:
            (self.dir / "frames").mkdir(exist_ok=True)
        meta_doc = {
            "session_id": session_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(meta or {}),
        }
        (self.dir / "session_meta.json").write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")

        self._imu_file = (self.dir / "imu_rows.csv").open("w", newline="", encoding="utf-8")
        self._imu_writer = csv.writer(self._imu_file)
        self._imu_writer.writerow(["sample_id", "pi_ns", "ax", "ay", "az", "gx", "gy", "gz", "calibrated"])

        self._frm_file = (self.dir / "frames_index.csv").open("w", newline="", encoding="utf-8")
        self._frm_writer = csv.writer(self._frm_file)
        self._frm_writer.writerow(["sequence", "frame_id", "pi_ns", "receiver_ns", "is_usable", "roll_deg", "drop_reason"])

        self._act_file = (self.dir / "actions.jsonl").open("w", encoding="utf-8")
        self._query_embs: list[np.ndarray] = []
        self._query_frame_ids: list[int] = []
        self._closed = False

    def log_step(
        self,
        packet: SensorPacket,
        quality: QualityReport | None,
        action: UserAction | None,
        embedding: np.ndarray | None = None,
    ) -> None:
        if self._closed:
            return
        for row in packet.imu_rows:
            self._imu_writer.writerow([*row, int(packet.calibrated)])
        self._frm_writer.writerow([
            packet.sequence,
            packet.frame_id if packet.frame_id is not None else "",
            packet.pi_timestamp_ns,
            packet.receiver_timestamp_ns,
            int(quality.is_usable) if quality else 0,
            quality.roll_corrected_deg if quality else 0.0,
            quality.drop_reason or "" if quality else "",
        ])
        if self.save_jpegs and packet.has_frame():
            (self.dir / "frames" / f"frame_{packet.frame_id:06d}.jpg").write_bytes(packet.jpeg_bytes)
        if embedding is not None:
            self._query_embs.append(np.asarray(embedding, dtype=np.float16))
            self._query_frame_ids.append(packet.frame_id if packet.frame_id is not None else -1)
        if action is not None:
            self._act_file.write(json.dumps(action.to_dict()) + "\n")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._imu_file.close()
        self._frm_file.close()
        self._act_file.close()
        if self._query_embs:
            np.savez_compressed(
                self.dir / "embeddings_query.npz",
                embeddings=np.vstack(self._query_embs),
                frame_ids=np.asarray(self._query_frame_ids, dtype=np.int64),
            )
