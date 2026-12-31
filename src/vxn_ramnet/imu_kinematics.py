"""Tilt-proof causal IMU kinematic engine (0.5 s past-only window).

Tracks:
- Dynamic 'True Up' gravity direction (handles tilted / crooked belt wearing).
- Walking vs. stopped state with hysteresis.
- Horizontal turn angle & discrete LEFT / RIGHT / TURNAROUND events.
- Frame steadiness flag.

Intentionally performs NO linear cm-distance integration.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .contracts import MotionState, MotionSummary, TurnEvent


@dataclass
class ImuParams:
    window_seconds: float = 0.5
    walking_accel_std_on: float = 0.45
    walking_accel_std_off: float = 0.28
    walking_gyro_rms_on: float = 0.22
    turn_angle_deg: float = 35.0
    turnaround_angle_deg: float = 140.0
    min_turn_duration_s: float = 0.35
    gravity_alpha_still: float = 0.08


class ImuKinematics:
    def __init__(self, params: ImuParams | None = None) -> None:
        self.p = params or ImuParams()
        self._buf: deque[list[float]] = deque()
        self._gravity: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._gravity_ready = False
        self._motion = MotionState.STOPPED
        self._accum_yaw_deg = 0.0
        self._turn_duration_s = 0.0
        self._last_ts_ns: int | None = None

    def reset(self) -> None:
        self._buf.clear()
        self._gravity = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._gravity_ready = False
        self._motion = MotionState.STOPPED
        self._accum_yaw_deg = 0.0
        self._turn_duration_s = 0.0
        self._last_ts_ns = None

    def update(self, rows: list[list[float]]) -> MotionSummary:
        """Ingest calibrated IMU rows and return causal motion summary."""
        window_ns = int(self.p.window_seconds * 1e9)
        for row in rows:
            if len(row) != 8:
                continue
            ts = int(row[1])
            vals = row[2:]
            if not all(math.isfinite(float(x)) for x in vals):
                continue
            if self._last_ts_ns is not None and ts <= self._last_ts_ns:
                continue
            # Integrate horizontal yaw around current True-Up gravity vector
            if self._last_ts_ns is not None:
                dt = (ts - self._last_ts_ns) / 1e9
                if 0.0 < dt <= 0.15:
                    gyro = np.array(vals[3:6], dtype=np.float64)
                    yaw_rate = float(np.dot(gyro, self._gravity))
                    if abs(yaw_rate) > 0.08:
                        self._accum_yaw_deg += math.degrees(yaw_rate * dt)
                        self._turn_duration_s += dt
                    elif abs(yaw_rate) < 0.04:
                        # Decay tiny stray drift gently when walking straight
                        self._accum_yaw_deg *= 0.96
                        self._turn_duration_s = max(0.0, self._turn_duration_s - dt)
            self._last_ts_ns = ts
            self._buf.append(row)

        if not self._buf:
            return MotionSummary(
                motion_state=self._motion,
                turn_event=TurnEvent.NONE,
                delta_yaw_deg=0.0,
                gravity_unit=tuple(float(x) for x in self._gravity),  # type: ignore[arg-type]
                is_steady=True,
                sample_count=0,
            )

        cutoff = int(self._buf[-1][1]) - window_ns
        while self._buf and int(self._buf[0][1]) < cutoff:
            self._buf.popleft()

        arr = np.asarray(self._buf, dtype=np.float64)
        acc = arr[:, 2:5]
        gyr = arr[:, 5:8]
        acc_mag = np.linalg.norm(acc, axis=1)
        acc_std = float(np.std(acc_mag))
        gyr_rms = float(np.sqrt(np.mean(np.sum(gyr * gyr, axis=1))))

        # Update gravity direction smoothly when steady (or initialize immediately)
        acc_mean = np.mean(acc, axis=0)
        norm = float(np.linalg.norm(acc_mean))
        if norm > 5.0:
            unit = acc_mean / norm
            if not self._gravity_ready:
                self._gravity = unit
                self._gravity_ready = True
            elif acc_std < 0.6 and gyr_rms < 0.35:
                alpha = self.p.gravity_alpha_still
                blended = (1.0 - alpha) * self._gravity + alpha * unit
                bn = float(np.linalg.norm(blended))
                if bn > 1e-6:
                    self._gravity = blended / bn

        # Hysteresis walking/stopped classification
        if self._motion == MotionState.STOPPED:
            if acc_std >= self.p.walking_accel_std_on or gyr_rms >= self.p.walking_gyro_rms_on:
                self._motion = MotionState.WALKING
        else:
            if acc_std <= self.p.walking_accel_std_off and gyr_rms < self.p.walking_gyro_rms_on * 0.8:
                self._motion = MotionState.STOPPED

        turn_event = TurnEvent.NONE
        if self._turn_duration_s >= self.p.min_turn_duration_s:
            if abs(self._accum_yaw_deg) >= self.p.turnaround_angle_deg:
                turn_event = TurnEvent.TURNAROUND
            elif self._accum_yaw_deg >= self.p.turn_angle_deg:
                turn_event = TurnEvent.LEFT
            elif self._accum_yaw_deg <= -self.p.turn_angle_deg:
                turn_event = TurnEvent.RIGHT

        is_steady = gyr_rms < 1.2
        return MotionSummary(
            motion_state=self._motion,
            turn_event=turn_event,
            delta_yaw_deg=round(self._accum_yaw_deg, 2),
            gravity_unit=tuple(float(x) for x in self._gravity),  # type: ignore[arg-type]
            is_steady=is_steady,
            sample_count=len(self._buf),
            gyro_rms_rad_s=round(gyr_rms, 4),
            accel_std_m_s2=round(acc_std, 4),
        )

    def consume_turn_delta(self) -> float:
        """Read and reset accumulated yaw delta (used when saving a new keyframe)."""
        val = self._accum_yaw_deg
        self._accum_yaw_deg = 0.0
        self._turn_duration_s = 0.0
        return val
