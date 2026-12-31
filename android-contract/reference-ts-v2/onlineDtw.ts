import { KeyframeNode, MotionSummary, TurnEvent } from './contracts';
import { angleDiffDeg, wrapAngle180 } from './imuKinematics';
import { dotSimilarity } from './memoryGraph';

export interface MatchEstimate {
  bestNodeId: number;
  totalNodes: number;
  matchedEdgeId: string;
  bestSimilarity: number;
  secondBestSimilarity: number;
  margin: number;
  dtwCost: number;
  headingErrorDeg: number;
  headingReversed: boolean;
  progressPercent: number;
  isWarmingUp: boolean;
  turnConflict: boolean;
  atTurnTag: TurnEvent;
  lookaheadTurnTag: TurnEvent;
  atGoal: boolean;
}

function turnCost(qTurn: TurnEvent, nTurn: TurnEvent): { cost: number; weight: number; conflict: boolean } {
  if (qTurn === 'NONE' && nTurn === 'NONE') return { cost: 0, weight: 0, conflict: false };
  if (qTurn === 'NONE' && nTurn !== 'NONE') return { cost: 0.2, weight: 0, conflict: false };
  if (qTurn !== 'NONE' && nTurn === 'NONE') {
    return { cost: qTurn === 'TURNAROUND' ? 1.0 : 0.78, weight: 0.32, conflict: true };
  }
  if (qTurn === nTurn) return { cost: 0, weight: 0.28, conflict: false };
  return { cost: 1.0, weight: 0.38, conflict: true };
}

/**
 * VXN-RAMNet v2 Visual-Inertial Causal DTW Matcher:
 * - Fuses EfficientNet-B0 visual cosine similarity + circular IMU heading alignment +
 *   confirmed discrete turns + motion consistency inside a 10-frame causal DP window.
 * - Auto-locks heading offset and applies ultra-gentle drift correction during high-confidence
 *   straight matches so long walks stay aligned.
 * - Catches wrong-branch junction turns and 180° reversals reliably.
 */
export class OnlineCausalDtw {
  private readonly historyFrames = 10;
  private readonly localRadius = 10;
  private readonly maxAdvance = 3;
  private readonly staySkipPen = 0.015;
  private readonly relocalizeGapS = 2.0;
  private readonly relocalizeFloor = 0.50;
  private readonly warmupFrames = 3;

  private history: { emb: number[]; turn: TurnEvent; headingDeg: number; moving: boolean; ts: number }[] = [];
  private lastIdx: number | null = null;
  private lastTs: number | null = null;
  private framesSinceReset = 0;

  private headingLocked = false;
  private headingOffsetDeg = 0;
  private prevTurnTag: TurnEvent = 'NONE';

  constructor(private readonly nodes: KeyframeNode[]) {
    if (nodes.length === 0) throw new Error('OnlineCausalDtw requires non-empty nodes');
  }

  reset(): void {
    this.history = [];
    this.lastIdx = null;
    this.lastTs = null;
    this.framesSinceReset = 0;
    this.headingLocked = false;
    this.headingOffsetDeg = 0;
    this.prevTurnTag = 'NONE';
  }

  update(embedding: number[], motion: MotionSummary, timestampNs: number): MatchEstimate {
    if (this.lastTs !== null && (timestampNs - this.lastTs) / 1e9 > this.relocalizeGapS) {
      this.reset();
    }
    this.lastTs = timestampNs;

    const confirmedTurn: TurnEvent =
      motion.turnConfidence === 'CONFIRMED' ? motion.turnEvent : 'NONE';

    this.history.push({
      emb: embedding,
      turn: confirmedTurn,
      headingDeg: motion.headingDeg,
      moving: motion.motionState === 'WALKING',
      ts: timestampNs,
    });
    if (this.history.length > this.historyFrames) this.history.shift();
    this.framesSinceReset++;

    const nRef = this.nodes.length;
    const qLen = this.history.length;
    const candStart =
      this.lastIdx === null || this.framesSinceReset <= this.warmupFrames
        ? 0
        : Math.max(0, this.lastIdx - 2);
    const candEnd =
      this.lastIdx === null || this.framesSinceReset <= this.warmupFrames
        ? nRef
        : Math.min(nRef, this.lastIdx + this.localRadius + 1);
    const nCand = candEnd - candStart;

    const cost: number[][] = Array.from({ length: qLen }, () => new Array<number>(nCand).fill(0));
    const latestSims = new Array<number>(nCand).fill(0);

    for (let t = 0; t < qLen; t++) {
      const h = this.history[t];
      const alignedHeading = wrapAngle180(h.headingDeg + this.headingOffsetDeg);
      for (let j = 0; j < nCand; j++) {
        const node = this.nodes[candStart + j];
        const sim = dotSimilarity(h.emb, node.embedding);
        if (t === qLen - 1) latestSims[j] = sim;

        // 1. Visual embedding distance [0..1]
        let c = Math.max(0, Math.min(1, (1 - sim) * 0.5));

        // 2. Circular IMU heading alignment cost [0..1]
        if (this.headingLocked) {
          const refHeading = node.headingDeg ?? 0;
          const hDiff = Math.abs(angleDiffDeg(alignedHeading, refHeading)) / 180;
          c = 0.70 * c + 0.30 * hDiff;
        }

        // 3. Confirmed discrete turn cost
        if (h.turn !== 'NONE') {
          const tc = turnCost(h.turn, node.turnTag);
          if (tc.weight > 0) c = (1 - tc.weight) * c + tc.weight * tc.cost;
        }

        // 4. Tiny motion-consistency bonus/penalty
        const nodeMoving = node.motionState === 'WALKING';
        if (h.moving !== nodeMoving) c += 0.015;

        cost[t][j] = c;
      }
    }

    // Monotonic causal dynamic programming alignment
    const dp: number[][] = Array.from({ length: qLen }, () => new Array<number>(nCand).fill(Infinity));
    for (let j = 0; j < nCand; j++) dp[0][j] = cost[0][j];
    for (let t = 1; t < qLen; t++) {
      for (let j = 0; j < nCand; j++) {
        let bestPrev = dp[t - 1][j] + this.staySkipPen;
        for (let step = 1; step <= this.maxAdvance; step++) {
          if (j - step >= 0) {
            const pen = step === 1 ? 0 : this.staySkipPen * (step - 1);
            const val = dp[t - 1][j - step] + pen;
            if (val < bestPrev) bestPrev = val;
          }
        }
        dp[t][j] = cost[t][j] + bestPrev;
      }
    }

    let bestLocal = 0;
    let bestScore = Infinity;
    for (let j = 0; j < nCand; j++) {
      if (dp[qLen - 1][j] < bestScore) {
        bestScore = dp[qLen - 1][j];
        bestLocal = j;
      }
    }
    const bestIdx = candStart + bestLocal;
    const bestSim = latestSims[bestLocal];
    const dtwCostPerFrame = bestScore / Math.max(1, qLen);

    // Distinctiveness margin vs runner-up outside ±2 nodes
    let secondBest = -1;
    for (let j = 0; j < nRef; j++) {
      if (Math.abs(j - bestIdx) <= 2) continue;
      const s = dotSimilarity(embedding, this.nodes[j].embedding);
      if (s > secondBest) secondBest = s;
    }

    const matched = this.nodes[bestIdx];

    // Lock heading offset on first strong visual lock; gentle drift trim on high-conf straight match
    if (!this.headingLocked && bestSim >= 0.66 && this.framesSinceReset >= this.warmupFrames) {
      this.headingOffsetDeg = wrapAngle180((matched.headingDeg ?? 0) - motion.headingDeg);
      this.headingLocked = true;
    } else if (this.headingLocked && bestSim >= 0.82 && matched.turnTag === 'NONE') {
      const targetOff = wrapAngle180((matched.headingDeg ?? 0) - motion.headingDeg);
      const err = angleDiffDeg(targetOff, this.headingOffsetDeg);
      if (Math.abs(err) < 25) {
        this.headingOffsetDeg = wrapAngle180(this.headingOffsetDeg + 0.04 * err);
      }
    }

    const alignedHeading = wrapAngle180(motion.headingDeg + this.headingOffsetDeg);
    const headingErr = this.headingLocked
      ? Math.abs(angleDiffDeg(alignedHeading, matched.headingDeg ?? 0))
      : 0;
    const headingReversed =
      this.headingLocked && headingErr >= 130 && matched.turnTag !== 'TURNAROUND';

    this.lastIdx = bestSim < this.relocalizeFloor ? null : bestIdx;
    const tc = turnCost(confirmedTurn, matched.turnTag);

    // 2-frame consensus smoothing for rock-solid turn cues
    const rawTurnTag = matched.turnTag;
    const smoothedTurn: TurnEvent =
      rawTurnTag === this.prevTurnTag || rawTurnTag === 'NONE' || rawTurnTag === 'TURNAROUND'
        ? rawTurnTag
        : 'NONE';
    this.prevTurnTag = rawTurnTag;

    // Lookahead 1..3 nodes ahead for upcoming LEFT / RIGHT / TURNAROUND
    let lookahead: TurnEvent = 'NONE';
    for (let off = 1; off <= 3; off++) {
      if (bestIdx + off < nRef) {
        const tt = this.nodes[bestIdx + off].turnTag;
        if (tt === 'LEFT' || tt === 'RIGHT' || tt === 'TURNAROUND') {
          lookahead = tt;
          break;
        }
      }
    }

    return {
      bestNodeId: matched.nodeId,
      totalNodes: nRef,
      matchedEdgeId: matched.edgeId,
      bestSimilarity: Math.round(bestSim * 1000) / 1000,
      secondBestSimilarity: Math.round(secondBest * 1000) / 1000,
      margin: Math.round((bestSim - secondBest) * 1000) / 1000,
      dtwCost: Math.round(dtwCostPerFrame * 1000) / 1000,
      headingErrorDeg: Math.round(headingErr * 10) / 10,
      headingReversed,
      progressPercent: Math.round((100 * bestIdx) / Math.max(1, nRef - 1)),
      isWarmingUp: this.framesSinceReset < this.warmupFrames,
      turnConflict: tc.conflict,
      atTurnTag: smoothedTurn,
      lookaheadTurnTag: lookahead,
      atGoal: bestIdx >= nRef - 1,
    };
  }
}
