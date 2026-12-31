import {
  ActionKind,
  DirectionMode,
  MotionSummary,
  Priority,
  QualityReport,
  RouteStatus,
  SPOKEN_PHRASES,
  SensorPacket,
  UserAction,
} from './contracts';
import { MatchEstimate } from './onlineDtw';

export class DecisionPolicy {
  private readonly unknownFloor = 0.50;
  private readonly minMargin = 0.025;
  private readonly highSim = 0.76;
  private readonly highMargin = 0.07;
  private readonly offRouteStreakTarget = 3;
  private readonly tofStopMm = 700;

  private unknownStreak = 0;
  private lastAction: ActionKind | null = null;
  private lastSpokenMs = 0;

  constructor(private readonly routeId: string, private readonly directionMode: DirectionMode) {}

  reset(): void {
    this.unknownStreak = 0;
    this.lastAction = null;
    this.lastSpokenMs = 0;
  }

  private shouldSpeak(action: ActionKind, priority: Priority, nowMs: number): boolean {
    if (priority === 'FAULT' || priority === 'SAFETY') return true;
    if (action !== this.lastAction) return true;
    const elapsedS = (nowMs - this.lastSpokenMs) / 1000;
    const cd =
      action === 'CONTINUE_STRAIGHT'
        ? 8
        : action === 'TURN_AROUND'
        ? 2.5
        : action === 'TURN_LEFT' || action === 'TURN_RIGHT'
        ? 3
        : 4;
    return elapsedS >= cd;
  }

  private emit(
    action: ActionKind,
    priority: Priority,
    status: RouteStatus,
    tsNs: number,
    nowMs: number,
    reason: string,
    motion: MotionSummary,
    match: MatchEstimate | null = null,
    conf: 'HIGH' | 'MEDIUM' | 'LOW' | 'NONE' = 'NONE',
    latencyMs: number | null = null
  ): UserAction {
    const speak = this.shouldSpeak(action, priority, nowMs);
    if (speak) {
      this.lastAction = action;
      this.lastSpokenMs = nowMs;
    }
    return {
      action,
      spoken: SPOKEN_PHRASES[action],
      priority,
      status,
      routeId: this.routeId,
      directionMode: this.directionMode,
      matchedEdgeId: match ? match.matchedEdgeId : null,
      matchedNodeId: match ? match.bestNodeId : null,
      totalNodes: match ? match.totalNodes : 0,
      progressPercent: match ? match.progressPercent : 0,
      confidenceLabel: conf,
      timestampNs: tsNs,
      reason,
      shouldSpeak: speak,
      similarity: match ? match.bestSimilarity : null,
      margin: match ? match.margin : null,
      dtwCost: match ? match.dtwCost : null,
      headingErrorDeg: match ? match.headingErrorDeg : null,
      imuTurn: motion.displayTurn,
      latencyMs,
    };
  }

  decide(
    packet: SensorPacket,
    quality: QualityReport,
    motion: MotionSummary,
    match: MatchEstimate | null,
    nowMs: number,
    latencyMs: number | null
  ): UserAction {
    const ts = packet.piTimestampNs;

    // 1. Sensor fault / stale packet
    if (quality.dropReason && (quality.dropReason.startsWith('camera_error') || quality.dropReason === 'stale_packet')) {
      return this.emit('STOP_SENSOR_FAULT', 'FAULT', 'FAULT', ts, nowMs, quality.dropReason, motion, null, 'NONE', latencyMs);
    }

    // 2. V2 ToF obstacle safety
    if (packet.tofStatus === 'VALID' && packet.tofDistanceMm !== null && packet.tofDistanceMm < this.tofStopMm) {
      return this.emit(
        'STOP_OBSTACLE',
        'SAFETY',
        match && match.bestSimilarity >= this.unknownFloor ? 'ON_ROUTE' : 'UNCERTAIN',
        ts,
        nowMs,
        `tof=${packet.tofDistanceMm}mm`,
        motion,
        match,
        'NONE',
        latencyMs
      );
    }

    // 3. Immediate IMU 180° reversal / wrong-direction heading detection
    const routeExpectsUturn =
      match && (match.atTurnTag === 'TURNAROUND' || match.lookaheadTurnTag === 'TURNAROUND');
    if (
      (motion.turnConfidence === 'CONFIRMED' && motion.turnEvent === 'TURNAROUND' && !routeExpectsUturn) ||
      (match && match.headingReversed)
    ) {
      this.unknownStreak = 0;
      return this.emit(
        'TURN_AROUND',
        'ROUTE',
        'OFF_ROUTE',
        ts,
        nowMs,
        match?.headingReversed ? `heading_reversed_${match.headingErrorDeg}°` : `imu_180_${motion.completedTurnDeg}°`,
        motion,
        match,
        'HIGH',
        latencyMs
      );
    }

    // 4. Wait if frame unusable or DTW warming up
    if (!quality.isUsable || !match || match.isWarmingUp) {
      return this.emit('SLOW_DOWN_UNCERTAIN', 'ROUTE', 'UNCERTAIN', ts, nowMs, quality.dropReason ?? 'warming_up', motion, match, 'LOW', latencyMs);
    }

    // 5. Wrong branch / turn conflict
    if (match.turnConflict) {
      this.unknownStreak = 0;
      return this.emit('TURN_AROUND', 'ROUTE', 'OFF_ROUTE', ts, nowMs, `turn_conflict_${motion.turnEvent}`, motion, match, 'MEDIUM', latencyMs);
    }

    // 6. Visual similarity off-route guard
    if (match.bestSimilarity < this.unknownFloor) {
      this.unknownStreak++;
      if (this.unknownStreak >= this.offRouteStreakTarget) {
        return this.emit('STOP_OFF_ROUTE', 'ROUTE', 'OFF_ROUTE', ts, nowMs, `low_sim_${match.bestSimilarity}`, motion, match, 'LOW', latencyMs);
      }
      return this.emit('SLOW_DOWN_UNCERTAIN', 'ROUTE', 'UNCERTAIN', ts, nowMs, `pending_off_route_${this.unknownStreak}`, motion, match, 'LOW', latencyMs);
    }

    this.unknownStreak = 0;
    if (match.margin < this.minMargin) {
      return this.emit('SLOW_DOWN_UNCERTAIN', 'ROUTE', 'UNCERTAIN', ts, nowMs, `low_margin_${match.margin}`, motion, match, 'LOW', latencyMs);
    }

    const conf = match.bestSimilarity >= this.highSim && match.margin >= this.highMargin ? 'HIGH' : 'MEDIUM';

    if (match.atGoal) return this.emit('ARRIVED', 'ROUTE', 'ON_ROUTE', ts, nowMs, 'goal_reached', motion, match, conf, latencyMs);
    if (match.atTurnTag === 'TURNAROUND') return this.emit('TURN_AROUND', 'ROUTE', 'ON_ROUTE', ts, nowMs, 'at_uturn', motion, match, conf, latencyMs);
    if (match.atTurnTag === 'LEFT') return this.emit('TURN_LEFT', 'ROUTE', 'ON_ROUTE', ts, nowMs, 'at_left_turn', motion, match, conf, latencyMs);
    if (match.atTurnTag === 'RIGHT') return this.emit('TURN_RIGHT', 'ROUTE', 'ON_ROUTE', ts, nowMs, 'at_right_turn', motion, match, conf, latencyMs);
    if (match.lookaheadTurnTag === 'TURNAROUND') return this.emit('TURN_AROUND', 'ROUTE', 'ON_ROUTE', ts, nowMs, 'approaching_uturn', motion, match, conf, latencyMs);
    if (match.lookaheadTurnTag === 'LEFT') return this.emit('PREPARE_LEFT', 'ROUTE', 'ON_ROUTE', ts, nowMs, 'approaching_left', motion, match, conf, latencyMs);
    if (match.lookaheadTurnTag === 'RIGHT') return this.emit('PREPARE_RIGHT', 'ROUTE', 'ON_ROUTE', ts, nowMs, 'approaching_right', motion, match, conf, latencyMs);
    return this.emit('CONTINUE_STRAIGHT', 'ROUTE', 'ON_ROUTE', ts, nowMs, `node_${match.bestNodeId}`, motion, match, conf, latencyMs);
  }
}
