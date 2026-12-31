"""Ordered evidence-gated decision policy with anti-chatter hysteresis & cooldowns."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import (
    ActionKind,
    Priority,
    QualityReport,
    RouteStatus,
    SensorPacket,
    TurnEvent,
    UserAction,
)
from .online_dtw import MatchEstimate


@dataclass
class PolicyParams:
    unknown_similarity_floor: float = 0.52
    min_candidate_margin: float = 0.03
    high_conf_similarity: float = 0.78
    high_conf_margin: float = 0.08
    off_route_streak: int = 3
    state_hysteresis_ticks: int = 2
    straight_cooldown_s: float = 10.0
    prepare_cooldown_s: float = 4.0
    turn_cooldown_s: float = 3.0
    uncertain_cooldown_s: float = 4.0
    tof_stop_distance_mm: int = 700


SPOKEN_PHRASES: dict[ActionKind, str] = {
    ActionKind.CONTINUE_STRAIGHT: "Go straight",
    ActionKind.PREPARE_LEFT: "Left turn ahead",
    ActionKind.PREPARE_RIGHT: "Right turn ahead",
    ActionKind.TURN_LEFT: "Turn left",
    ActionKind.TURN_RIGHT: "Turn right",
    ActionKind.TURN_AROUND: "Turn around",
    ActionKind.ARRIVED: "You have arrived",
    ActionKind.SLOW_DOWN_UNCERTAIN: "Uncertain, walk slowly",
    ActionKind.STOP_OFF_ROUTE: "Off route, please pause",
    ActionKind.STOP_OBSTACLE: "Stop, obstacle ahead",
    ActionKind.STOP_SENSOR_FAULT: "Sensor disconnected, pause",
}


class DecisionPolicy:
    def __init__(self, route_id: str, direction_mode: str, params: PolicyParams | None = None) -> None:
        self.route_id = route_id
        self.direction_mode = direction_mode
        self.p = params or PolicyParams()
        self._unknown_streak = 0
        self._last_spoken_action: ActionKind | None = None
        self._last_spoken_ts_ns: int = 0

    def reset(self) -> None:
        self._unknown_streak = 0
        self._last_spoken_action = None
        self._last_spoken_ts_ns = 0

    def _should_speak(self, action: ActionKind, priority: Priority, ts_ns: int) -> bool:
        if priority in (Priority.FAULT, Priority.SAFETY):
            return True
        if action != self._last_spoken_action:
            return True
        elapsed_s = (ts_ns - self._last_spoken_ts_ns) / 1e9
        cd = {
            ActionKind.CONTINUE_STRAIGHT: self.p.straight_cooldown_s,
            ActionKind.PREPARE_LEFT: self.p.prepare_cooldown_s,
            ActionKind.PREPARE_RIGHT: self.p.prepare_cooldown_s,
            ActionKind.TURN_LEFT: self.p.turn_cooldown_s,
            ActionKind.TURN_RIGHT: self.p.turn_cooldown_s,
            ActionKind.SLOW_DOWN_UNCERTAIN: self.p.uncertain_cooldown_s,
        }.get(action, 4.0)
        return elapsed_s >= cd

    def _emit(
        self,
        action: ActionKind,
        priority: Priority,
        status: RouteStatus,
        ts_ns: int,
        reason: str,
        match: MatchEstimate | None = None,
        conf: str = "NONE",
        latency_ms: float | None = None,
    ) -> UserAction:
        speak = self._should_speak(action, priority, ts_ns)
        if speak:
            self._last_spoken_action = action
            self._last_spoken_ts_ns = ts_ns
        return UserAction(
            action=action,
            spoken=SPOKEN_PHRASES[action],
            priority=priority,
            status=status,
            route_id=self.route_id,
            direction_mode=self.direction_mode,
            matched_edge_id=match.matched_edge_id if match else None,
            matched_node_id=match.best_node_id if match else None,
            progress_percent=match.progress_percent if match else 0,
            confidence_label=conf,
            timestamp_ns=ts_ns,
            reason=reason,
            should_speak=speak,
            similarity=match.best_similarity if match else None,
            margin=match.margin if match else None,
            latency_ms=latency_ms,
        )

    def decide(
        self,
        packet: SensorPacket,
        quality: QualityReport,
        match: MatchEstimate | None,
        latency_ms: float | None = None,
    ) -> UserAction:
        ts = packet.pi_timestamp_ns

        # Rule 1: P1 System Fault (immediate)
        if quality.drop_reason and (quality.drop_reason.startswith("camera_error") or quality.drop_reason == "stale_packet"):
            return self._emit(ActionKind.STOP_SENSOR_FAULT, Priority.FAULT, RouteStatus.FAULT, ts, quality.drop_reason, latency_ms=latency_ms)

        # Rule 2: P2 Obstacle Safety (V2 ToF — immediate & independent of route status)
        if packet.tof_status == "VALID" and packet.tof_distance_mm is not None and packet.tof_distance_mm < self.p.tof_stop_distance_mm:
            return self._emit(
                ActionKind.STOP_OBSTACLE,
                Priority.SAFETY,
                RouteStatus.ON_ROUTE if (match and match.best_similarity >= self.p.unknown_similarity_floor) else RouteStatus.UNCERTAIN,
                ts,
                f"tof_distance_mm={packet.tof_distance_mm}<{self.p.tof_stop_distance_mm}",
                match=match,
                latency_ms=latency_ms,
            )

        # Rule 3: Poor frame or still warming up
        if not quality.is_usable or match is None or match.is_warming_up:
            reason = quality.drop_reason or "warming_up"
            return self._emit(ActionKind.SLOW_DOWN_UNCERTAIN, Priority.ROUTE, RouteStatus.UNCERTAIN, ts, reason, match=match, conf="LOW", latency_ms=latency_ms)

        # Rule 4: Clear wrong-turn conflict detected by IMU
        if match.turn_conflict:
            self._unknown_streak = 0
            return self._emit(ActionKind.TURN_AROUND, Priority.ROUTE, RouteStatus.OFF_ROUTE, ts, "imu_turn_conflicts_with_route", match=match, conf="MEDIUM", latency_ms=latency_ms)

        # Rule 5: Unknown / Off-route streak
        if match.best_similarity < self.p.unknown_similarity_floor:
            self._unknown_streak += 1
            if self._unknown_streak >= self.p.off_route_streak:
                return self._emit(ActionKind.STOP_OFF_ROUTE, Priority.ROUTE, RouteStatus.OFF_ROUTE, ts, f"low_sim={match.best_similarity:.3f}_streak={self._unknown_streak}", match=match, conf="LOW", latency_ms=latency_ms)
            return self._emit(ActionKind.SLOW_DOWN_UNCERTAIN, Priority.ROUTE, RouteStatus.UNCERTAIN, ts, f"low_sim_pending={self._unknown_streak}/{self.p.off_route_streak}", match=match, conf="LOW", latency_ms=latency_ms)

        self._unknown_streak = 0

        # Rule 6: Ambiguous match (two places look too similar)
        if match.margin < self.p.min_candidate_margin:
            return self._emit(ActionKind.SLOW_DOWN_UNCERTAIN, Priority.ROUTE, RouteStatus.UNCERTAIN, ts, f"low_margin={match.margin:.3f}", match=match, conf="LOW", latency_ms=latency_ms)

        conf = "HIGH" if (match.best_similarity >= self.p.high_conf_similarity and match.margin >= self.p.high_conf_margin) else "MEDIUM"

        # Rule 7: Confidently on route
        if match.at_goal:
            return self._emit(ActionKind.ARRIVED, Priority.ROUTE, RouteStatus.ON_ROUTE, ts, "reached_goal_node", match=match, conf=conf, latency_ms=latency_ms)
        if match.at_turn_tag == TurnEvent.LEFT.value:
            return self._emit(ActionKind.TURN_LEFT, Priority.ROUTE, RouteStatus.ON_ROUTE, ts, "at_left_turn_node", match=match, conf=conf, latency_ms=latency_ms)
        if match.at_turn_tag == TurnEvent.RIGHT.value:
            return self._emit(ActionKind.TURN_RIGHT, Priority.ROUTE, RouteStatus.ON_ROUTE, ts, "at_right_turn_node", match=match, conf=conf, latency_ms=latency_ms)
        if match.lookahead_turn_tag == TurnEvent.LEFT.value:
            return self._emit(ActionKind.PREPARE_LEFT, Priority.ROUTE, RouteStatus.ON_ROUTE, ts, "approaching_left_turn", match=match, conf=conf, latency_ms=latency_ms)
        if match.lookahead_turn_tag == TurnEvent.RIGHT.value:
            return self._emit(ActionKind.PREPARE_RIGHT, Priority.ROUTE, RouteStatus.ON_ROUTE, ts, "approaching_right_turn", match=match, conf=conf, latency_ms=latency_ms)
        return self._emit(ActionKind.CONTINUE_STRAIGHT, Priority.ROUTE, RouteStatus.ON_ROUTE, ts, f"matched_node_{match.best_node_id}", match=match, conf=conf, latency_ms=latency_ms)
