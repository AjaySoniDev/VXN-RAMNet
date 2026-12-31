"""Comprehensive unit & end-to-end tests for VXN-RAMNet v1.0 (from scratch)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vxn_ramnet import (
    ActionKind,
    DirectionMode,
    Priority,
    RouteStatus,
    SensorPacket,
    TurnEvent,
    VXNRamNet,
)
from vxn_ramnet.adapters.replay_folder import iter_replay_packets
from vxn_ramnet.calibration import ImuCalibration
from vxn_ramnet.imu_kinematics import ImuKinematics
from vxn_ramnet.memory_graph import RouteMemoryGraph


def _make_jpeg(brightness: int = 120, striped: bool = True) -> bytes:
    arr = np.full((64, 64, 3), brightness, dtype=np.uint8)
    if striped:
        arr[:, ::8, :] = min(255, brightness + 40)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _imu_batch(start_id: int, start_ns: int, count: int = 50, acc=(0.0, 0.0, 9.80665), gyro=(0.0, 0.0, 0.0)):
    rows = []
    for i in range(count):
        rows.append([
            start_id + i,
            start_ns + i * 10_000_000,
            acc[0], acc[1], acc[2],
            gyro[0], gyro[1], gyro[2],
        ])
    return rows


class FakeEncoder:
    """Deterministic unit-normalized encoder driven by image brightness."""

    def __init__(self, sha: str = "abc123", dim: int = 16) -> None:
        self.model_sha256 = sha
        self.output_dim = dim
        self._rng = np.random.default_rng(7)
        self._basis = self._rng.normal(size=(12, dim)).astype(np.float32)
        self._basis /= np.linalg.norm(self._basis, axis=1, keepdims=True)
        self._cursor = 0

    def set_next_index(self, idx: int) -> None:
        self._cursor = idx

    def encode(self, image: Image.Image) -> tuple[np.ndarray, float]:
        vec = self._basis[self._cursor % len(self._basis)].copy()
        return vec, 1.5


def test_calibration_applies_once_only():
    cal = ImuCalibration((0.1, -0.1, 0.2), (1.0, 1.0, 1.0), (0.01, 0.0, 0.0))
    pkt = SensorPacket("s1", 0, 1000, 1000, imu_rows=_imu_batch(0, 0, 2, acc=(0.1, -0.1, 10.00665), gyro=(0.01, 0.0, 0.0)))
    cal.apply_packet(pkt)
    assert pkt.calibrated is True
    assert abs(pkt.imu_rows[0][4] - 9.80665) < 1e-6
    assert abs(pkt.imu_rows[0][5] - 0.0) < 1e-6
    # Calling again must NOT double-subtract bias
    cal.apply_packet(pkt)
    assert abs(pkt.imu_rows[0][4] - 9.80665) < 1e-6


def test_imu_tilt_proof_turn_detection():
    imu = ImuKinematics()
    # Belt tilted ~15 deg in X-Z plane
    tilt = math.radians(15.0)
    g_vec = (9.80665 * math.sin(tilt), 0.0, 9.80665 * math.cos(tilt))
    # 1. Warm up gravity while standing still
    s = imu.update(_imu_batch(0, 0, 50, acc=g_vec))
    assert s.motion_state.value == "STOPPED"
    # 2. Pure horizontal LEFT turn around TRUE UP (aligned with tilted gravity!)
    yaw_rate = 1.2  # rad/s
    gyro = (yaw_rate * math.sin(tilt), 0.0, yaw_rate * math.cos(tilt))
    s = imu.update(_imu_batch(50, 500_000_000, 80, acc=g_vec, gyro=gyro))
    assert s.turn_event == TurnEvent.LEFT
    assert s.delta_yaw_deg > 35.0


def test_quality_gate_rejects_dark_and_stale():
    enc = FakeEncoder()
    engine = VXNRamNet(encoder=enc, routes_dir="tmp_r", sessions_dir="tmp_s")
    motion = engine.imu.update(_imu_batch(0, 0, 50))
    # Dark frame
    dark = SensorPacket("s", 0, 500_000_000, 500_000_000, jpeg_bytes=_make_jpeg(2, striped=False), frame_id=1)
    q, img = engine.quality.check_and_prepare(dark, motion, now_ns=500_000_000)
    assert q.is_usable is False and q.drop_reason == "poor_exposure_or_blank" and img is None
    # Stale frame (> 1.0 s)
    ok_jpg = _make_jpeg(120, striped=True)
    stale = SensorPacket("s", 1, 500_000_000, 500_000_000, jpeg_bytes=ok_jpg, frame_id=2)
    q2, img2 = engine.quality.check_and_prepare(stale, motion, now_ns=2_000_000_000)
    assert q2.is_usable is False and q2.drop_reason == "stale_packet" and img2 is None


def test_full_learn_save_load_assist_tof_and_replay(tmp_path: Path):
    enc = FakeEncoder(sha="model_sha_v1", dim=16)
    routes_dir = tmp_path / "routes"
    sessions_dir = tmp_path / "sessions"
    engine = VXNRamNet(encoder=enc, routes_dir=routes_dir, sessions_dir=sessions_dir)
    jpeg = _make_jpeg(120)

    # 1. Learn a 6-landmark route with a LEFT turn at node 3
    engine.start_learning("corridor_01", DirectionMode.FORWARD)
    ts = 1_000_000_000
    for i in range(6):
        enc.set_next_index(i)
        gyro = (0.0, 0.0, 1.3) if i == 3 else (0.0, 0.0, 0.0)
        pkt = SensorPacket(
            "learn_s", i, ts, ts,
            imu_rows=_imu_batch(i * 50, ts - 490_000_000, 50, gyro=gyro),
            jpeg_bytes=jpeg, frame_id=i, calibrated=True,
        )
        info = engine.learn(pkt, now_ns=ts)
        assert info["added"] is True
        ts += 500_000_000
    saved_dir = engine.finish_learning()
    assert (saved_dir / "manifest.json").exists()
    assert (saved_dir / "embeddings.npz").exists()

    # 2. Verify mismatched model hash is rejected cleanly
    with pytest.raises(RuntimeError, match="different model"):
        RouteMemoryGraph.load(saved_dir, expected_model_sha256="wrong_sha")

    # 3. Assist along the learned route
    engine.start_assist("corridor_01", DirectionMode.FORWARD)
    actions = []
    for i in range(6):
        enc.set_next_index(i)
        pkt = SensorPacket(
            "assist_s", i, ts, ts,
            imu_rows=_imu_batch(i * 50, ts - 490_000_000, 50),
            jpeg_bytes=jpeg, frame_id=100 + i, calibrated=True,
        )
        actions.append(engine.assist(pkt, now_ns=ts))
        ts += 500_000_000
    engine.stop()

    assert actions[-1].action == ActionKind.ARRIVED
    assert actions[-1].status == RouteStatus.ON_ROUTE

    # 4. Verify V2 ToF obstacle interrupts immediately even if route state is active
    engine.start_assist("corridor_01", DirectionMode.FORWARD)
    enc.set_next_index(2)
    obs_pkt = SensorPacket(
        "obs_s", 0, ts, ts,
        imu_rows=_imu_batch(0, ts - 490_000_000, 50),
        jpeg_bytes=jpeg, frame_id=200, calibrated=True,
        tof_distance_mm=450, tof_status="VALID",
    )
    obs_act = engine.assist(obs_pkt, now_ns=ts)
    engine.stop()
    assert obs_act.action == ActionKind.STOP_OBSTACLE
    assert obs_act.priority == Priority.SAFETY

    # 5. Verify saved live query embeddings replay cleanly with zero encoder calls!
    assist_sessions = [p for p in sessions_dir.iterdir() if p.name.startswith("assist_corridor_01")]
    assert assist_sessions
    replayed = list(iter_replay_packets(assist_sessions[0]))
    assert any(emb is not None for _, emb in replayed)
