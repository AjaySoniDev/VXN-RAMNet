import { ImuCalibrator } from './calibration';
import {
  DirectionMode,
  MotionSummary,
  RouteMemory,
  SensorPacket,
  TurnEvent,
  UserAction,
} from './contracts';
import { DecisionPolicy } from './decisionPolicy';
import { LiteRTEncoder } from './encoder';
import { ImuKinematics } from './imuKinematics';
import { AdaptiveRouteBuilder, buildAutoReverseNodes } from './memoryGraph';
import { OnlineCausalDtw } from './onlineDtw';
import { QualityGate } from './qualityGate';

export class VXNRamNetEngine {
  readonly calibrator = new ImuCalibrator();
  readonly encoder = new LiteRTEncoder();
  readonly imu = new ImuKinematics();
  readonly quality = new QualityGate();

  private builder: AdaptiveRouteBuilder | null = null;
  private matcher: OnlineCausalDtw | null = null;
  private policy: DecisionPolicy | null = null;

  async init(): Promise<void> {
    await this.encoder.load();
  }

  startLearning(routeId: string, direction: DirectionMode, existing?: RouteMemory | null): void {
    this.stop();
    this.imu.reset();
    this.builder = new AdaptiveRouteBuilder(routeId, direction, this.encoder.modelSha256, existing);
  }

  learn(rawPacket: SensorPacket): {
    added: boolean;
    updatedTurn: boolean;
    reason: string;
    turnTag: TurnEvent;
    turnDeg: number;
    count: number;
    motion: MotionSummary;
    rollDeg: number;
    brightness: number | null;
  } {
    if (!this.builder) throw new Error('Call startLearning() first');
    const pkt = this.calibrator.applyPacket(rawPacket);
    const motion = this.imu.update(pkt.imuRows);
    const { quality, input } = this.quality.checkAndPrepare(pkt, motion, Date.now());
    if (!quality.isUsable || !input) {
      return {
        added: false,
        updatedTurn: false,
        reason: quality.dropReason ?? 'unusable',
        turnTag: 'NONE',
        turnDeg: 0,
        count: this.builder.getDirectionCount(),
        motion,
        rollDeg: quality.rollCorrectedDeg,
        brightness: quality.brightness,
      };
    }
    const { embedding } = this.encoder.encode(input.tensorInput);
    const yawDelta = this.imu.getAccumYawDeg();
    const res = this.builder.consider(embedding, motion, pkt.piTimestampNs, pkt.frameId, yawDelta);
    if (motion.turnConfidence === 'CONFIRMED' && (res.added || res.updatedTurn)) {
      this.imu.consumeTurnDelta();
    }
    return { ...res, motion, rollDeg: quality.rollCorrectedDeg, brightness: quality.brightness };
  }

  finishLearning(): RouteMemory {
    if (!this.builder) throw new Error('Call startLearning() first');
    const memory = this.builder.build();
    this.stop();
    return memory;
  }

  startAssist(memory: RouteMemory, direction: DirectionMode): { usedAutoReverse: boolean; nodeCount: number } {
    this.stop();
    if (memory.modelSha256 !== this.encoder.modelSha256) {
      throw new Error('Route model mismatch. Delete and re-teach.');
    }
    let nodes = memory.nodes.filter((n) => n.direction === direction);
    let usedAutoReverse = false;
    if (nodes.length === 0 && direction === 'reverse') {
      const forwardNodes = memory.nodes.filter((n) => n.direction === 'forward');
      if (forwardNodes.length > 0) {
        nodes = buildAutoReverseNodes(forwardNodes);
        usedAutoReverse = true;
      }
    }
    if (nodes.length === 0) {
      throw new Error(`No '${direction}' route saved yet.`);
    }
    this.imu.reset();
    this.matcher = new OnlineCausalDtw(nodes);
    this.policy = new DecisionPolicy(memory.routeId, direction);
    return { usedAutoReverse, nodeCount: nodes.length };
  }

  assist(rawPacket: SensorPacket): { action: UserAction; motion: MotionSummary; rollDeg: number } {
    if (!this.matcher || !this.policy) throw new Error('Call startAssist() first');
    const t0 = Date.now();
    const pkt = this.calibrator.applyPacket(rawPacket);
    const motion = this.imu.update(pkt.imuRows);
    const { quality, input } = this.quality.checkAndPrepare(pkt, motion, t0);
    let match = null;
    if (quality.isUsable && input) {
      const { embedding } = this.encoder.encode(input.tensorInput);
      match = this.matcher.update(embedding, motion, pkt.piTimestampNs);
    }
    const action = this.policy.decide(pkt, quality, motion, match, Date.now(), Date.now() - t0);
    return { action, motion, rollDeg: quality.rollCorrectedDeg };
  }

  stop(): void {
    this.builder = null;
    this.matcher = null;
    this.policy = null;
  }
}
