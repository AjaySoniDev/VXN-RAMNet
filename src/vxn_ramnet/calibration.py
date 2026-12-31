"""BMI270 calibration loader and single-application filter."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .contracts import SensorPacket


@dataclass(frozen=True)
class ImuCalibration:
    acc_bias: tuple[float, float, float]
    acc_scale: tuple[float, float, float]
    gyro_bias: tuple[float, float, float]
    gravity_ref: float = 9.80665
    sensor: str = "BMI270"

    @classmethod
    def identity(cls) -> "ImuCalibration":
        return cls((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))

    @classmethod
    def from_json(cls, path: str | Path) -> "ImuCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ab = tuple(float(x) for x in data["accelerometer_bias"])
        asc = tuple(float(x) for x in data["accelerometer_scale"])
        gb = tuple(float(x) for x in data["gyroscope_bias"])
        if len(ab) != 3 or len(asc) != 3 or len(gb) != 3:
            raise ValueError("Calibration vectors must have length 3")
        if not all(math.isfinite(x) for x in (*ab, *asc, *gb)):
            raise ValueError("Calibration contains non-finite values")
        return cls(
            acc_bias=ab,  # type: ignore[arg-type]
            acc_scale=asc,  # type: ignore[arg-type]
            gyro_bias=gb,  # type: ignore[arg-type]
            gravity_ref=float(data.get("gravity_reference", 9.80665)),
            sensor=str(data.get("sensor", "BMI270")),
        )

    def apply_row(self, row: list[float]) -> list[float]:
        """Apply bias/scale to one [sample_id, pi_ns, ax, ay, az, gx, gy, gz] row."""
        if len(row) != 8:
            raise ValueError(f"Expected 8 elements in IMU row, got {len(row)}")
        ax = (float(row[2]) - self.acc_bias[0]) * self.acc_scale[0]
        ay = (float(row[3]) - self.acc_bias[1]) * self.acc_scale[1]
        az = (float(row[4]) - self.acc_bias[2]) * self.acc_scale[2]
        gx = float(row[5]) - self.gyro_bias[0]
        gy = float(row[6]) - self.gyro_bias[1]
        gz = float(row[7]) - self.gyro_bias[2]
        return [row[0], row[1], ax, ay, az, gx, gy, gz]

    def apply_packet(self, packet: SensorPacket) -> SensorPacket:
        """Apply calibration ONCE — refuses to double-calibrate."""
        if packet.calibrated:
            return packet
        packet.imu_rows = [self.apply_row(r) for r in packet.imu_rows]
        packet.calibrated = True
        return packet
