import {
  DirectionMode,
  JunctionNode,
  KeyframeNode,
  MotionState,
  MotionSummary,
  RouteMemory,
  TurnEvent,
} from './contracts';
import { angleDiffDeg, wrapAngle180 } from './imuKinematics';

export function dotSimilarity(a: number[], b: number[]): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

export function invertTurn(turn: TurnEvent): TurnEvent {
  if (turn === 'LEFT') return 'RIGHT';
  if (turn === 'RIGHT') return 'LEFT';
  return turn;
}

/**
 * Generates an automatic 180° return edge from a recorded forward route:
 * - reverses landmark order
 * - shifts heading by 180°
 * - swaps LEFT <-> RIGHT turns (keeps TURNAROUND intact)
 */
export function buildAutoReverseNodes(forwardNodes: KeyframeNode[]): KeyframeNode[] {
  const reversed = [...forwardNodes].reverse();
  return reversed.map((n, idx) => ({
    ...n,
    nodeId: idx,
    edgeId: 'reverse_auto_0',
    direction: 'reverse',
    turnTag: invertTurn(n.turnTag),
    outgoingHint: n.outgoingHint ? invertTurn(n.outgoingHint) : undefined,
    turnAngleDeg: -(n.turnAngleDeg ?? 0),
    headingDeg: wrapAngle180((n.headingDeg ?? 0) + 180),
  }));
}

/**
 * Topological junction detector:
 * Identifies shared visual places (cosine similarity >= 0.84) where distinct
 * route segments leave at diverging headings (>= 40° apart), e.g., left vs right fork.
 */
export function detectJunctions(nodes: KeyframeNode[]): JunctionNode[] {
  const junctions: JunctionNode[] = [];
  const used = new Set<string>();
  const key = (n: KeyframeNode) => `${n.edgeId}:${n.nodeId}`;

  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    if (used.has(key(a))) continue;
    const branches = [
      {
        edgeId: a.edgeId,
        direction: a.direction,
        nodeId: a.nodeId,
        outgoingHeadingDeg: a.headingDeg ?? 0,
        turnTag: a.turnTag,
      },
    ];
    for (let j = i + 1; j < nodes.length; j++) {
      const b = nodes[j];
      if (b.edgeId === a.edgeId && Math.abs(b.nodeId - a.nodeId) < 3) continue;
      if (used.has(key(b))) continue;
      const sim = dotSimilarity(a.embedding, b.embedding);
      const hDiff = Math.abs(angleDiffDeg(a.headingDeg ?? 0, b.headingDeg ?? 0));
      if (sim >= 0.84 && hDiff >= 40) {
        branches.push({
          edgeId: b.edgeId,
          direction: b.direction,
          nodeId: b.nodeId,
          outgoingHeadingDeg: b.headingDeg ?? 0,
          turnTag: b.turnTag,
        });
        used.add(key(b));
      }
    }
    if (branches.length >= 2) {
      used.add(key(a));
      junctions.push({
        junctionId: `j_${junctions.length}`,
        branches,
      });
    }
  }
  return junctions;
}

export class AdaptiveRouteBuilder {
  private readonly simThreshold = 0.86;
  private readonly headingDeltaDeg = 32;
  private readonly minNodes = 3;
  private nodes: KeyframeNode[];
  private lastEmb: number[] | null = null;
  private lastHeadingDeg = 0;
  private lastMotion: MotionState | null = null;
  private lastSavedTurnNs = 0;

  constructor(
    private readonly routeId: string,
    private readonly direction: DirectionMode,
    private readonly modelSha256: string,
    existing?: RouteMemory | null
  ) {
    this.nodes = existing
      ? existing.nodes.filter((n) => n.direction !== direction)
      : [];
  }

  consider(
    embedding: number[],
    motion: MotionSummary,
    timestampNs: number,
    frameId: number | null,
    accumYawDeg: number
  ): { added: boolean; updatedTurn: boolean; reason: string; turnTag: TurnEvent; turnDeg: number; count: number } {
    const dirNodes = this.nodes.filter((n) => n.direction === this.direction);
    const hasConfirmedTurn =
      motion.turnConfidence === 'CONFIRMED' && motion.turnEvent !== 'NONE';

    // Attach confirmed turn to the previous node if it arrived immediately after saving it
    if (hasConfirmedTurn && dirNodes.length > 0 && timestampNs !== this.lastSavedTurnNs) {
      const prev = dirNodes[dirNodes.length - 1];
      const dtS = (timestampNs - prev.timestampNs) / 1e9;
      if (prev.turnTag === 'NONE' && dtS >= 0 && dtS <= 2.2) {
        prev.turnTag = motion.turnEvent;
        prev.outgoingHint = motion.turnEvent;
        prev.turnAngleDeg = motion.completedTurnDeg;
        prev.headingDeg = motion.headingDeg;
        this.lastHeadingDeg = motion.headingDeg;
        this.lastSavedTurnNs = timestampNs;
        return {
          added: false,
          updatedTurn: true,
          reason: `${motion.turnEvent} (${Math.round(motion.completedTurnDeg)}°)`,
          turnTag: motion.turnEvent,
          turnDeg: motion.completedTurnDeg,
          count: dirNodes.length,
        };
      }
    }

    let reason = '';
    const turnTag: TurnEvent = hasConfirmedTurn ? motion.turnEvent : 'NONE';
    const headingJump = Math.abs(wrapAngle180(motion.headingDeg - this.lastHeadingDeg));

    if (!this.lastEmb) {
      reason = 'START';
    } else if (hasConfirmedTurn) {
      reason = `${motion.turnEvent} (${Math.round(motion.completedTurnDeg)}°)`;
    } else {
      const sim = dotSimilarity(embedding, this.lastEmb);
      if (sim < this.simThreshold) reason = `SCENE (${sim.toFixed(2)})`;
      else if (headingJump >= this.headingDeltaDeg) reason = `HDG (${Math.round(headingJump)}°)`;
      else if (this.lastMotion === 'STOPPED' && motion.motionState === 'WALKING') reason = 'WALK';
    }

    this.lastMotion = motion.motionState;
    if (!reason) {
      return {
        added: false,
        updatedTurn: false,
        reason: 'skipped_redundant',
        turnTag: 'NONE',
        turnDeg: 0,
        count: dirNodes.length,
      };
    }

    this.nodes.push({
      nodeId: dirNodes.length,
      edgeId: `${this.direction}_0`,
      direction: this.direction,
      turnTag,
      outgoingHint: turnTag,
      motionState: motion.motionState,
      accumYawDeg: Math.round(accumYawDeg * 10) / 10,
      headingDeg: Math.round(motion.headingDeg * 10) / 10,
      turnAngleDeg: hasConfirmedTurn ? motion.completedTurnDeg : 0,
      gravityUnit: motion.gravityUnit,
      timestampNs,
      sourceFrameId: frameId,
      embedding,
    });
    this.lastEmb = embedding;
    this.lastHeadingDeg = motion.headingDeg;
    if (hasConfirmedTurn) this.lastSavedTurnNs = timestampNs;

    return {
      added: true,
      updatedTurn: false,
      reason,
      turnTag,
      turnDeg: hasConfirmedTurn ? motion.completedTurnDeg : 0,
      count: dirNodes.length + 1,
    };
  }

  getDirectionCount(): number {
    return this.nodes.filter((n) => n.direction === this.direction).length;
  }

  build(): RouteMemory {
    const cnt = this.getDirectionCount();
    if (cnt < this.minNodes) {
      throw new Error(`Need at least ${this.minNodes} landmarks (${cnt} saved).`);
    }
    const junctions = detectJunctions(this.nodes);
    return {
      schemaVersion: '2.0.0',
      routeId: this.routeId,
      modelSha256: this.modelSha256,
      nodes: this.nodes,
      junctions,
      savedUtc: new Date().toISOString(),
    };
  }
}
