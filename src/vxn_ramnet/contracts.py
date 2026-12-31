"""Core data contracts for VXN-RAMNet v1.0 (SensorPacket -> UserAction)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class DirectionMode(str, Enum):
    FORWARD = "forward"
    REVERSE = "reverse"


class MotionState(str, Enum):
    STOPPED = "STOPPED"
    WALKING = "WALKING"


class TurnEvent(str, Enum):
    NONE = "NONE"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    TURNAROUND = "TURNAROUND"


class Priority(str, Enum):
    FAULT = "FAULT"
    SAFETY = "SAFETY"
    ROUTE = "ROUTE"


class RouteStatus(str, Enum):
    LEARNING = "LEARNING"
    ON_ROUTE = "ON_ROUTE"
    UNCERTAIN = "UNCERTAIN"
    OFF_ROUTE = "OFF_ROUTE"
    FAULT = "FAULT"


class ActionKind(str, Enum):
    CONTINUE_STRAIGHT = "CONTINUE_STRAIGHT"
    PREPARE_LEFT = "PREPARE_LEFT"
    PREPARE_RIGHT = "PREPARE_RIGHT"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    TURN_AROUND = "TURN_AROUND"
    ARRIVED = "ARRIVED"
    SLOW_DOWN_UNCERTAIN = "SLOW_DOWN_UNCERTAIN"
    STOP_OFF_ROUTE = "STOP_OFF_ROUTE"
    STOP_OBSTACLE = "STOP_OBSTACLE"
    STOP_SENSOR_FAULT = "STOP_SENSOR_FAULT"


@dataclass
class SensorPacket:
    """One synchronized sensor packet from VisionX-Belt (or replay)."""

    session_id: str
    sequence: int
    pi_timestamp_ns: int
    receiver_timestamp_ns: int
    imu_rows: list[list[float]] = field(default_factory=list)
    jpeg_bytes: bytes = b""
    frame_id: int | None = None
    frame_extracted_ns: int | None = None
    width: int = 640
    height: int = 480
    imu_missing: int = 0
    imu_read_errors: int = 0
    camera_error: str | None = None
    calibrated: bool = False
    tof_distance_mm: int | None = None
    tof_status: str | None = None

    def has_frame(self) -> bool:
        return bool(self.jpeg_bytes) and self.frame_id is not None


@dataclass
class QualityReport:
    is_usable: bool
    freshness_ms: float
    brightness_ok: bool
    blur_ok: bool
    roll_corrected_deg: float = 0.0
    pitch_warning: bool = False
    drop_reason: str | None = None


@dataclass
class MotionSummary:
    motion_state: MotionState
    turn_event: TurnEvent
    delta_yaw_deg: float
    gravity_unit: tuple[float, float, float]
    is_steady: bool
    sample_count: int
    gyro_rms_rad_s: float = 0.0
    accel_std_m_s2: float = 0.0


@dataclass
class UserAction:
    """Single deterministic guidance output ready for bone-conduction TTS."""

    action: ActionKind
    spoken: str
    priority: Priority
    status: RouteStatus
    route_id: str
    direction_mode: str
    matched_edge_id: str | None
    matched_node_id: int | None
    progress_percent: int
    confidence_label: str
    timestamp_ns: int
    reason: str
    should_speak: bool = True
    similarity: float | None = None
    margin: float | None = None
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.value
        data["priority"] = self.priority.value
        data["status"] = self.status.value
        return data
