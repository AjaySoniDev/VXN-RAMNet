import { ImuRow, MotionState, MotionSummary, TurnConfidence, TurnEvent } from './contracts';

export function wrapAngle180(deg: number): number {
  let a = deg % 360;
  if (a > 180) a -= 360;
  if (a <= -180) a += 360;
  return a;
}

export function angleDiffDeg(a: number, b: number): number {
  return wrapAngle180(a - b);
}

/**
 * High-precision tilt-proof causal IMU kinematic engine (v2).
 * - Rejects small tilts/wobbles via a 3D gyro perpendicularity check (yawDominance >= 0.55):
 *   pitch/roll tilts NEVER trigger LEFT, RIGHT, or TURNAROUND.
 * - Never emits a vague "TURNING" status — waits for clean settle (0.35 s) OR crosses 130°
 *   for instant 180° turnaround lock, then outputs a final LEFT / RIGHT / 180° / STRAIGHT.
 * - Keeps residual gyro drift minimal via stationary online bias adaptation.
 */
export class ImuKinematics {
  private buf: ImuRow[] = [];
  private gravity: [number, number, number] = [0, 0, 1];
  private gravityReady = false;
  private motion: MotionState = 'STOPPED';
  private lastTsNs: number | null = null;

  private headingDeg = 0;
  private residualYawBiasRadS = 0;

  // Turn segment state machine (internal only — never surfaces "TURNING")
  private segActive = false;
  private segAccumDeg = 0;
  private segPeakDeg = 0;
  private segActiveS = 0;
  private segQuietS = 0;
  private segTurnaroundLatched = false;

  // Unconsumed finalized turn for AdaptiveRouteBuilder / DTW
  private pendingTurn: TurnEvent = 'NONE';
  private pendingTurnDeg = 0;
  private pendingAgeS = 0;
  private readonly pendingHoldS = 1.6;

  // Displayed final turn held cleanly for UI readability (never flickers back to NONE immediately)
  private displayTurn: TurnEvent = 'NONE';
  private displayTurnDeg = 0;
  private displayAgeS = 0;
  private readonly displayHoldS = 4.0;

  // Strict tilt-proof physical thresholds
  private readonly windowNs = 500_000_000;
  private readonly accelOn = 0.45;
  private readonly accelOff = 0.26;
  private readonly gyroOn = 0.24;

  private readonly minYawDominance = 0.55; // >=55% of total rotation must be around True-Up
  private readonly turnStartRadS = 0.42;    // ~24 deg/s intentional turn (ignores small tilts!)
  private readonly turnKeepRadS = 0.22;     // ~12.6 deg/s releases cleanly on settle
  private readonly settleDurationS = 0.35;  // snappy finalization
  private readonly minTurnDurationS = 0.28;
  private readonly maxTurnDurationS = 4.0;  // prevents ever getting stuck mid-segment
  private readonly leftRightMinDeg = 48;    // real turn, ignores shoulder sway / small tilt
  private readonly turnaroundMinDeg = 130;  // 180° reverse lock

  private readonly gravityAlphaCalm = 0.10;
  private readonly gravityAlphaTilt = 0.16;
  private readonly biasAlpha = 0.025;

  reset(): void {
    this.buf = [];
    this.gravity = [0, 0, 1];
    this.gravityReady = false;
    this.motion = 'STOPPED';
    this.lastTsNs = null;
    this.headingDeg = 0;
    this.residualYawBiasRadS = 0;
    this.segActive = false;
    this.segAccumDeg = 0;
    this.segPeakDeg = 0;
    this.segActiveS = 0;
    this.segQuietS = 0;
    this.segTurnaroundLatched = false;
    this.pendingTurn = 'NONE';
    this.pendingTurnDeg = 0;
    this.pendingAgeS = 0;
    this.displayTurn = 'NONE';
    this.displayTurnDeg = 0;
    this.displayAgeS = 0;
  }

  private classifyAngle(deg: number): TurnEvent {
    const absDeg = Math.abs(deg);
    if (absDeg >= this.turnaroundMinDeg) return 'TURNAROUND';
    if (absDeg >= this.leftRightMinDeg) return deg > 0 ? 'LEFT' : 'RIGHT';
    return 'NONE';
  }

  private finalizeSegment(): void {
    if (this.segActiveS >= this.minTurnDurationS) {
      const chosen =
        Math.abs(this.segPeakDeg) >= Math.abs(this.segAccumDeg) * 0.85
          ? this.segPeakDeg
          : this.segAccumDeg;
      const ev = this.classifyAngle(chosen);
      if (ev !== 'NONE') {
        const rounded = Math.round(chosen * 10) / 10;
        this.pendingTurn = ev;
        this.pendingTurnDeg = rounded;
        this.pendingAgeS = 0;
        this.displayTurn = ev;
        this.displayTurnDeg = rounded;
        this.displayAgeS = 0;
      }
    }
    this.segActive = false;
    this.segAccumDeg = 0;
    this.segPeakDeg = 0;
    this.segActiveS = 0;
    this.segQuietS = 0;
    this.segTurnaroundLatched = false;
  }

  update(rows: ImuRow[]): MotionSummary {
    for (const r of rows) {
      if (this.lastTsNs !== null && r.piNs <= this.lastTsNs) continue;
      if (this.lastTsNs !== null) {
        const dt = (r.piNs - this.lastTsNs) / 1e9;
        if (dt > 0 && dt <= 0.15) {
          // 1. Update fast-tracking gravity axis immediately when non-yaw tilting happens
          const gNormInstant = Math.sqrt(r.ax * r.ax + r.ay * r.ay + r.az * r.az);
          const gyroNorm = Math.sqrt(r.gx * r.gx + r.gy * r.gy + r.gz * r.gz);
          const rawYawRate =
            r.gx * this.gravity[0] +
            r.gy * this.gravity[1] +
            r.gz * this.gravity[2];
          const yawDominance =
            gyroNorm > 0.08 ? Math.abs(rawYawRate) / gyroNorm : 0;

          if (gNormInstant > 8.2 && gNormInstant < 11.4 && yawDominance < 0.45 && gyroNorm > 0.10) {
            const a = this.gravityAlphaTilt;
            const bx = (1 - a) * this.gravity[0] + a * (r.ax / gNormInstant);
            const by = (1 - a) * this.gravity[1] + a * (r.ay / gNormInstant);
            const bz = (1 - a) * this.gravity[2] + a * (r.az / gNormInstant);
            const bn = Math.sqrt(bx * bx + by * by + bz * bz);
            if (bn > 1e-6) this.gravity = [bx / bn, by / bn, bz / bn];
          }

          // 2. Reject pure pitch/roll tilts — only accumulate genuine yaw around True-Up
          const yawRate = rawYawRate - this.residualYawBiasRadS;
          const isTrueYaw = yawDominance >= this.minYawDominance;
          const dDeg = isTrueYaw ? (yawRate * dt * 180) / Math.PI : 0;

          if (isTrueYaw && Math.abs(yawRate) > 0.08) {
            this.headingDeg = wrapAngle180(this.headingDeg + dDeg);
          }

          // 3. Age held events
          if (this.pendingTurn !== 'NONE') {
            this.pendingAgeS += dt;
            if (this.pendingAgeS >= this.pendingHoldS) {
              this.pendingTurn = 'NONE';
              this.pendingTurnDeg = 0;
              this.pendingAgeS = 0;
            }
          }
          if (this.displayTurn !== 'NONE') {
            this.displayAgeS += dt;
            if (this.displayAgeS >= this.displayHoldS) {
              this.displayTurn = 'NONE';
              this.displayTurnDeg = 0;
              this.displayAgeS = 0;
            }
          }

          // 4. Strict Turn-Segment State Machine
          const absYaw = isTrueYaw ? Math.abs(yawRate) : 0;
          if (!this.segActive) {
            if (absYaw >= this.turnStartRadS) {
              this.segActive = true;
              this.segAccumDeg = dDeg;
              this.segPeakDeg = dDeg;
              this.segActiveS = dt;
              this.segQuietS = 0;
              this.segTurnaroundLatched = false;
            }
          } else {
            this.segAccumDeg += dDeg;
            if (Math.abs(this.segAccumDeg) > Math.abs(this.segPeakDeg)) {
              this.segPeakDeg = this.segAccumDeg;
            }
            this.segActiveS += dt;

            // Fast safety lock for 180° complete reverse
            if (!this.segTurnaroundLatched && Math.abs(this.segPeakDeg) >= this.turnaroundMinDeg) {
              this.segTurnaroundLatched = true;
              const rounded = Math.round(this.segPeakDeg * 10) / 10;
              this.pendingTurn = 'TURNAROUND';
              this.pendingTurnDeg = rounded;
              this.pendingAgeS = 0;
              this.displayTurn = 'TURNAROUND';
              this.displayTurnDeg = rounded;
              this.displayAgeS = 0;
            }

            if (absYaw >= this.turnKeepRadS) {
              this.segQuietS = 0;
            } else {
              this.segQuietS += dt;
              if (this.segQuietS >= this.settleDurationS) {
                this.finalizeSegment();
              }
            }

            if (this.segActive && this.segActiveS >= this.maxTurnDurationS) {
              this.finalizeSegment();
            }
          }
        }
      }
      this.lastTsNs = r.piNs;
      this.buf.push(r);
    }

    if (this.buf.length === 0) {
      return {
        motionState: this.motion,
        turnEvent: 'NONE',
        displayTurn: this.displayTurn,
        turnConfidence: 'NONE',
        deltaYawDeg: 0,
        completedTurnDeg: this.displayTurnDeg,
        headingDeg: Math.round(this.headingDeg * 10) / 10,
        gravityUnit: [...this.gravity] as [number, number, number],
        isSteady: true,
        sampleCount: 0,
        gyroRmsRadS: 0,
        accelStdMS2: 0,
      };
    }

    const cutoff = this.buf[this.buf.length - 1].piNs - this.windowNs;
    while (this.buf.length > 0 && this.buf[0].piNs < cutoff) {
      this.buf.shift();
    }

    const n = this.buf.length;
    let sumAx = 0, sumAy = 0, sumAz = 0;
    let sumMag = 0, sumMag2 = 0, sumG2 = 0, sumYawRaw = 0;
    for (const r of this.buf) {
      sumAx += r.ax; sumAy += r.ay; sumAz += r.az;
      const mag = Math.sqrt(r.ax * r.ax + r.ay * r.ay + r.az * r.az);
      sumMag += mag;
      sumMag2 += mag * mag;
      sumG2 += r.gx * r.gx + r.gy * r.gy + r.gz * r.gz;
      sumYawRaw +=
        r.gx * this.gravity[0] +
        r.gy * this.gravity[1] +
        r.gz * this.gravity[2];
    }
    const meanMag = sumMag / n;
    const accelStd = Math.sqrt(Math.max(0, sumMag2 / n - meanMag * meanMag));
    const gyroRms = Math.sqrt(sumG2 / n);

    // Calm gravity baseline update
    const mx = sumAx / n, my = sumAy / n, mz = sumAz / n;
    const gNorm = Math.sqrt(mx * mx + my * my + mz * mz);
    if (gNorm > 5.0) {
      const ux = mx / gNorm, uy = my / gNorm, uz = mz / gNorm;
      if (!this.gravityReady) {
        this.gravity = [ux, uy, uz];
        this.gravityReady = true;
      } else if (accelStd < 0.6 && gyroRms < 0.35) {
        const a = this.gravityAlphaCalm;
        const bx = (1 - a) * this.gravity[0] + a * ux;
        const by = (1 - a) * this.gravity[1] + a * uy;
        const bz = (1 - a) * this.gravity[2] + a * uz;
        const bn = Math.sqrt(bx * bx + by * by + bz * bz);
        if (bn > 1e-6) this.gravity = [bx / bn, by / bn, bz / bn];
      }
    }

    // Online residual gyro bias adaptation when strictly stationary
    if (accelStd < 0.16 && gyroRms < 0.06 && !this.segActive) {
      const meanYaw = sumYawRaw / n;
      this.residualYawBiasRadS =
        (1 - this.biasAlpha) * this.residualYawBiasRadS + this.biasAlpha * meanYaw;
    }

    // Hysteresis walking / stopped classifier
    if (this.motion === 'STOPPED') {
      if (accelStd >= this.accelOn || gyroRms >= this.gyroOn) this.motion = 'WALKING';
    } else {
      if (accelStd <= this.accelOff && gyroRms < this.gyroOn * 0.8) this.motion = 'STOPPED';
    }

    const turnEvent: TurnEvent = this.pendingTurn;
    const turnConfidence: TurnConfidence = turnEvent !== 'NONE' ? 'CONFIRMED' : 'NONE';

    return {
      motionState: this.motion,
      turnEvent,
      displayTurn: this.displayTurn,
      turnConfidence,
      deltaYawDeg: Math.round((this.segActive ? this.segAccumDeg : this.pendingTurnDeg) * 10) / 10,
      completedTurnDeg: this.pendingTurn !== 'NONE' ? this.pendingTurnDeg : this.displayTurnDeg,
      headingDeg: Math.round(this.headingDeg * 10) / 10,
      gravityUnit: [...this.gravity] as [number, number, number],
      isSteady: gyroRms < 1.2,
      sampleCount: n,
      gyroRmsRadS: Math.round(gyroRms * 1000) / 1000,
      accelStdMS2: Math.round(accelStd * 1000) / 1000,
    };
  }

  getHeadingDeg(): number {
    return this.headingDeg;
  }

  getAccumYawDeg(): number {
    return this.segActive ? this.segAccumDeg : this.pendingTurnDeg;
  }

  consumeTurnDelta(): number {
    const val = this.pendingTurnDeg;
    this.pendingTurn = 'NONE';
    this.pendingTurnDeg = 0;
    this.pendingAgeS = 0;
    return val;
  }
}
