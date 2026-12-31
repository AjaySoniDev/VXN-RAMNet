"""Public VXNRamNet v1.0 facade: SensorPacket -> UserAction."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np

from .calibration import ImuCalibration
from .config import VxnConfig, load_config
from .contracts import (
    ActionKind,
    DirectionMode,
    Priority,
    RouteStatus,
    SensorPacket,
    UserAction,
)
from .decision_policy import DecisionPolicy, PolicyParams
from .encoder import EmbeddingBackend, LiteRTEncoder
from .imu_kinematics import ImuKinematics, ImuParams
from .logger import SessionLogger
from .memory_graph import AdaptiveRouteBuilder, MemoryParams, RouteMemoryGraph
from .online_dtw import DtwParams, OnlineCausalDtw
from .quality_gate import QualityGate, QualityParams


class VXNRamNet:
    """Independent, hardware-agnostic streaming route-memory engine."""

    def __init__(
        self,
        encoder: EmbeddingBackend,
        calibration: ImuCalibration | None = None,
        config: VxnConfig | None = None,
        routes_dir: str | Path = "routes",
        sessions_dir: str | Path = "sessions",
    ) -> None:
        self.encoder = encoder
        self.calibration = calibration or ImuCalibration.identity()
        self.config = config or VxnConfig()
        self.routes_dir = Path(routes_dir)
        self.sessions_dir = Path(sessions_dir)

        qg = self.config.section("quality_gate")
        vb = self.config.section("visionx_belt")
        self.quality = QualityGate(QualityParams(
            max_packet_age_s=float(qg.get("max_packet_age_s", 1.0)),
            min_brightness=float(qg.get("min_brightness", 18.0)),
            max_brightness=float(qg.get("max_brightness", 245.0)),
            min_contrast_std=float(qg.get("min_contrast_std", 8.0)),
            max_gyro_blur_rad_s=float(qg.get("max_gyro_blur_rad_s", 1.6)),
            enable_roll_leveling=bool(qg.get("enable_roll_leveling", True)),
            max_roll_correct_deg=float(qg.get("max_roll_correct_deg", 30.0)),
            pitch_warning_deg=float(qg.get("pitch_warning_deg", 25.0)),
            roll_sign=int(vb.get("roll_sign", 1)),
        ))

        ik = self.config.section("imu_kinematics")
        self.imu = ImuKinematics(ImuParams(
            window_seconds=float(ik.get("window_seconds", 0.5)),
            walking_accel_std_on=float(ik.get("walking_accel_std_on", 0.45)),
            walking_accel_std_off=float(ik.get("walking_accel_std_off", 0.28)),
            walking_gyro_rms_on=float(ik.get("walking_gyro_rms_on", 0.22)),
            turn_angle_deg=float(ik.get("turn_angle_deg", 35.0)),
            turnaround_angle_deg=float(ik.get("turnaround_angle_deg", 140.0)),
            min_turn_duration_s=float(ik.get("min_turn_duration_s", 0.35)),
            gravity_alpha_still=float(ik.get("gravity_alpha_still", 0.08)),
        ))

        mg = self.config.section("memory_graph")
        self._mem_params = MemoryParams(
            keyframe_similarity_threshold=float(mg.get("keyframe_similarity_threshold", 0.85)),
            keyframe_yaw_delta_deg=float(mg.get("keyframe_yaw_delta_deg", 25.0)),
            min_nodes_to_save=int(mg.get("min_nodes_to_save", 3)),
        )

        dt = self.config.section("online_dtw")
        self._dtw_params = DtwParams(
            history_frames=int(dt.get("history_frames", 8)),
            local_radius_nodes=int(dt.get("local_radius_nodes", 10)),
            max_advance_nodes=int(dt.get("max_advance_nodes", 3)),
            stay_or_skip_penalty=float(dt.get("stay_or_skip_penalty", 0.015)),
            relocalize_gap_s=float(dt.get("relocalize_gap_s", 1.5)),
            relocalize_sim_floor=float(dt.get("relocalize_sim_floor", 0.52)),
            warmup_frames=int(dt.get("warmup_frames", 3)),
            turn_mismatch_weight=float(dt.get("turn_mismatch_weight", 0.25)),
            turn_match_weight=float(dt.get("turn_match_weight", 0.15)),
            lookahead_min_nodes=int(dt.get("lookahead_min_nodes", 2)),
            lookahead_max_nodes=int(dt.get("lookahead_max_nodes", 4)),
        )

        dp = self.config.section("decision_policy")
        self._pol_params = PolicyParams(
            unknown_similarity_floor=float(dp.get("unknown_similarity_floor", 0.52)),
            min_candidate_margin=float(dp.get("min_candidate_margin", 0.03)),
            high_conf_similarity=float(dp.get("high_conf_similarity", 0.78)),
            high_conf_margin=float(dp.get("high_conf_margin", 0.08)),
            off_route_streak=int(dp.get("off_route_streak", 3)),
            state_hysteresis_ticks=int(dp.get("state_hysteresis_ticks", 2)),
            straight_cooldown_s=float(dp.get("straight_cooldown_s", 10.0)),
            prepare_cooldown_s=float(dp.get("prepare_cooldown_s", 4.0)),
            turn_cooldown_s=float(dp.get("turn_cooldown_s", 3.0)),
            uncertain_cooldown_s=float(dp.get("uncertain_cooldown_s", 4.0)),
            tof_stop_distance_mm=int(dp.get("tof_stop_distance_mm", 700)),
        )

        self._builder: AdaptiveRouteBuilder | None = None
        self._matcher: OnlineCausalDtw | None = None
        self._policy: DecisionPolicy | None = None
        self._logger: SessionLogger | None = None
        self._active_route: str = ""
        self._active_direction: DirectionMode = DirectionMode.FORWARD

    @classmethod
    def from_config(cls, config_path: str | Path) -> "VXNRamNet":
        cfg = load_config(config_path)
        enc_cfg = cfg.section("encoder")
        encoder = LiteRTEncoder(
            model_path=cfg.resolve_path(str(enc_cfg.get("model_path", "models/efficientnet_b0_embed_fp16.tflite"))),
            manifest_path=cfg.resolve_path(str(enc_cfg.get("manifest_path", "models/model_manifest.json"))),
            input_size=tuple(int(x) for x in enc_cfg.get("input_size", [224, 224])),  # type: ignore[arg-type]
            output_dim=int(enc_cfg.get("output_dim", 1280)),
        )
        cal_rel = cfg.section("visionx_belt").get("calibration_path")
        cal_path = cfg.resolve_path(str(cal_rel)) if cal_rel else None
        cal = ImuCalibration.from_json(cal_path) if (cal_path and cal_path.exists()) else ImuCalibration.identity()
        return cls(encoder=encoder, calibration=cal, config=cfg)

    def start_learning(
        self,
        route_id: str,
        direction: str | DirectionMode = DirectionMode.FORWARD,
        save_jpegs: bool = False,
    ) -> None:
        self.stop()
        d = DirectionMode(direction)
        self.imu.reset()
        existing: RouteMemoryGraph | None = None
        rdir = self.routes_dir / route_id
        if (rdir / "manifest.json").exists():
            existing = RouteMemoryGraph.load(rdir, expected_model_sha256=self.encoder.model_sha256)
        self._builder = AdaptiveRouteBuilder(route_id, d, self.encoder.model_sha256, self._mem_params, existing=existing)
        self._active_route = route_id
        self._active_direction = d
        sid = f"learn_{route_id}_{d.value}_{uuid.uuid4().hex[:8]}"
        self._logger = SessionLogger(
            self.sessions_dir,
            sid,
            {"mode": "learning", "route_id": route_id, "direction": d.value, "model_sha256": self.encoder.model_sha256},
            save_jpegs=save_jpegs,
        )

    def learn(self, packet: SensorPacket, now_ns: int | None = None) -> dict:
        if self._builder is None:
            raise RuntimeError("Call start_learning() first")
        pkt = self.calibration.apply_packet(packet)
        motion = self.imu.update(pkt.imu_rows)
        now = now_ns if now_ns is not None else time.monotonic_ns()
        quality, img = self.quality.check_and_prepare(pkt, motion, now)
        added = False
        reason = quality.drop_reason or "no_frame"
        emb: np.ndarray | None = None
        if quality.is_usable and img is not None:
            emb, _ = self.encoder.encode(img)
            yaw_delta = self.imu._accum_yaw_deg
            added, reason = self._builder.consider(emb, motion, pkt.pi_timestamp_ns, pkt.frame_id, yaw_delta)
            if added:
                self.imu.consume_turn_delta()
        if self._logger:
            self._logger.log_step(pkt, quality, None, emb)
        return {
            "added": added,
            "reason": reason,
            "total_nodes": len(self._builder._nodes),
            "motion_state": motion.motion_state.value,
            "turn_event": motion.turn_event.value,
        }

    def finish_learning(self) -> Path:
        if self._builder is None:
            raise RuntimeError("Call start_learning() first")
        graph = self._builder.build()
        saved_dir = graph.save(self.routes_dir)
        self.stop()
        return saved_dir

    def start_assist(
        self,
        route_id: str,
        direction: str | DirectionMode = DirectionMode.FORWARD,
        save_jpegs: bool = False,
    ) -> None:
        self.stop()
        d = DirectionMode(direction)
        graph = RouteMemoryGraph.load(self.routes_dir / route_id, expected_model_sha256=self.encoder.model_sha256)
        nodes, embs = graph.edge_nodes(d)
        if not nodes:
            raise ValueError(f"Route '{route_id}' has no '{d.value}' edge recorded")
        self.imu.reset()
        self._matcher = OnlineCausalDtw(nodes, embs, self._dtw_params)
        self._policy = DecisionPolicy(route_id, d.value, self._pol_params)
        self._active_route = route_id
        self._active_direction = d
        sid = f"assist_{route_id}_{d.value}_{uuid.uuid4().hex[:8]}"
        self._logger = SessionLogger(
            self.sessions_dir,
            sid,
            {"mode": "assist", "route_id": route_id, "direction": d.value, "model_sha256": self.encoder.model_sha256},
            save_jpegs=save_jpegs,
        )

    def assist(
        self,
        packet: SensorPacket,
        now_ns: int | None = None,
        precomputed_embedding: np.ndarray | None = None,
    ) -> UserAction:
        if self._matcher is None or self._policy is None:
            raise RuntimeError("Call start_assist() first")
        t0 = time.perf_counter()
        pkt = self.calibration.apply_packet(packet)
        motion = self.imu.update(pkt.imu_rows)
        now = now_ns if now_ns is not None else time.monotonic_ns()

        if precomputed_embedding is not None:
            from .contracts import QualityReport
            quality = QualityReport(True, 0.0, True, True)
            emb: np.ndarray | None = np.asarray(precomputed_embedding, dtype=np.float32)
        else:
            quality, img = self.quality.check_and_prepare(pkt, motion, now)
            emb = None
            if quality.is_usable and img is not None:
                emb, _ = self.encoder.encode(img)

        match = None
        if emb is not None:
            match = self._matcher.update(emb, motion, pkt.pi_timestamp_ns)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        action = self._policy.decide(pkt, quality, match, latency_ms=latency_ms)
        if self._logger:
            self._logger.log_step(pkt, quality, action, emb)
        return action

    def fault_action(self, reason: str) -> UserAction:
        return UserAction(
            action=ActionKind.STOP_SENSOR_FAULT,
            spoken="Sensor disconnected, pause",
            priority=Priority.FAULT,
            status=RouteStatus.FAULT,
            route_id=self._active_route,
            direction_mode=self._active_direction.value,
            matched_edge_id=None,
            matched_node_id=None,
            progress_percent=0,
            confidence_label="NONE",
            timestamp_ns=time.monotonic_ns(),
            reason=reason,
            should_speak=True,
        )

    def stop(self) -> None:
        if self._logger is not None:
            self._logger.close()
            self._logger = None
        self._builder = None
        self._matcher = None
        self._policy = None
