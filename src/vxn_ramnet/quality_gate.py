"""Freshness, image quality, and gravity-based roll auto-leveling gate."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .contracts import MotionSummary, QualityReport, SensorPacket


@dataclass
class QualityParams:
    max_packet_age_s: float = 1.0
    min_brightness: float = 18.0
    max_brightness: float = 245.0
    min_contrast_std: float = 8.0
    max_gyro_blur_rad_s: float = 1.6
    enable_roll_leveling: bool = True
    max_roll_correct_deg: float = 30.0
    pitch_warning_deg: float = 25.0
    roll_sign: int = 1


class QualityGate:
    def __init__(self, params: QualityParams | None = None) -> None:
        self.p = params or QualityParams()

    def check_and_prepare(
        self,
        packet: SensorPacket,
        motion: MotionSummary,
        now_ns: int,
    ) -> tuple[QualityReport, Image.Image | None]:
        age_ms = max(0.0, (now_ns - packet.receiver_timestamp_ns) / 1e6)

        if packet.camera_error:
            return QualityReport(False, age_ms, False, False, drop_reason=f"camera_error:{packet.camera_error}"), None
        if age_ms > self.p.max_packet_age_s * 1000.0:
            return QualityReport(False, age_ms, False, False, drop_reason="stale_packet"), None
        if not packet.has_frame():
            return QualityReport(False, age_ms, False, False, drop_reason="no_frame"), None

        try:
            img = Image.open(io.BytesIO(packet.jpeg_bytes)).convert("RGB")
        except Exception as exc:
            return QualityReport(False, age_ms, False, False, drop_reason=f"bad_jpeg:{exc}"), None

        gray = np.asarray(img.resize((64, 48)).convert("L"), dtype=np.float32)
        mean_b = float(np.mean(gray))
        std_b = float(np.std(gray))
        brightness_ok = (self.p.min_brightness <= mean_b <= self.p.max_brightness) and (std_b >= self.p.min_contrast_std)
        if not brightness_ok:
            return QualityReport(False, age_ms, False, True, drop_reason="poor_exposure_or_blank"), None

        blur_ok = motion.gyro_rms_rad_s <= self.p.max_gyro_blur_rad_s
        if not blur_ok:
            return QualityReport(False, age_ms, True, False, drop_reason="high_motion_blur"), None

        # Gravity-based sideways roll auto-leveling & pitch warning
        gx, gy, gz = motion.gravity_unit
        roll_deg = math.degrees(math.atan2(gy, max(1e-6, abs(gz))))
        pitch_deg = abs(math.degrees(math.atan2(gx, max(1e-6, math.sqrt(gy * gy + gz * gz)))))
        pitch_warning = pitch_deg >= self.p.pitch_warning_deg

        corrected_deg = 0.0
        if self.p.enable_roll_leveling and 3.0 <= abs(roll_deg) <= self.p.max_roll_correct_deg:
            corrected_deg = round(-self.p.roll_sign * roll_deg, 2)
            # Rotate back to level; crop safely inside canvas or use black edge fill
            img = img.rotate(corrected_deg, resample=Image.BILINEAR, expand=False)

        return (
            QualityReport(
                is_usable=True,
                freshness_ms=round(age_ms, 2),
                brightness_ok=True,
                blur_ok=True,
                roll_corrected_deg=corrected_deg,
                pitch_warning=pitch_warning,
            ),
            img,
        )
