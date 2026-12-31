import jpeg from 'jpeg-js';
import { Buffer } from 'buffer';
import { MotionSummary, QualityReport, SensorPacket } from './contracts';

export interface DecodedRgb {
  width: number;
  height: number;
  /** Raw 0..255 float32 RGB flattened [224 * 224 * 3] ready for EfficientNet-B0 LiteRT */
  tensorInput: Float32Array;
}

const INPUT_W = 224;
const INPUT_H = 224;

export class QualityGate {
  private readonly maxAgeMs = 1500;
  private readonly maxGyroBlur = 1.6;
  private readonly minBrightness = 8;
  private readonly maxBrightness = 250;
  private readonly pitchWarningDeg = 25;
  private readonly rollSign = 1;

  checkAndPrepare(
    packet: SensorPacket,
    motion: MotionSummary,
    nowMs: number
  ): { quality: QualityReport; input: DecodedRgb | null } {
    const ageMs = Math.max(0, nowMs - packet.receiverTimestampMs);

    if (packet.cameraError) {
      return {
        quality: { isUsable: false, freshnessMs: ageMs, brightness: null, brightnessOk: false, blurOk: false, rollCorrectedDeg: 0, pitchWarning: false, dropReason: `camera_error:${packet.cameraError}` },
        input: null,
      };
    }
    if (ageMs > this.maxAgeMs) {
      return {
        quality: { isUsable: false, freshnessMs: ageMs, brightness: null, brightnessOk: false, blurOk: false, rollCorrectedDeg: 0, pitchWarning: false, dropReason: 'stale_packet' },
        input: null,
      };
    }
    if (!packet.jpegBytes || packet.frameId === null) {
      return {
        quality: { isUsable: false, freshnessMs: ageMs, brightness: null, brightnessOk: false, blurOk: false, rollCorrectedDeg: 0, pitchWarning: false, dropReason: 'no_frame' },
        input: null,
      };
    }
    if (motion.gyroRmsRadS > this.maxGyroBlur) {
      return {
        quality: { isUsable: false, freshnessMs: ageMs, brightness: null, brightnessOk: true, blurOk: false, rollCorrectedDeg: 0, pitchWarning: false, dropReason: 'high_motion_blur' },
        input: null,
      };
    }

    let decoded: { width: number; height: number; data: Uint8Array };
    try {
      decoded = jpeg.decode(Buffer.from(packet.jpegBytes), { useTArray: true, formatAsRGBA: true });
    } catch {
      return {
        quality: { isUsable: false, freshnessMs: ageMs, brightness: null, brightnessOk: false, blurOk: false, rollCorrectedDeg: 0, pitchWarning: false, dropReason: 'bad_jpeg' },
        input: null,
      };
    }

    // Gravity roll angle (de-roll camera automatically for crooked belt wearing)
    const [gx, gy, gz] = motion.gravityUnit;
    const rollDeg = (Math.atan2(gy, Math.max(1e-6, Math.abs(gz))) * 180) / Math.PI;
    const pitchDeg = Math.abs((Math.atan2(gx, Math.max(1e-6, Math.sqrt(gy * gy + gz * gz))) * 180) / Math.PI);
    const applyRoll = Math.abs(rollDeg) >= 3 && Math.abs(rollDeg) <= 30;
    const correctedDeg = applyRoll ? -this.rollSign * rollDeg : 0;
    const rad = (correctedDeg * Math.PI) / 180;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);

    // Resize (and de-roll) directly into 224x224 raw 0..255 float32 RGB tensor
    const sw = decoded.width;
    const sh = decoded.height;
    const src = decoded.data;
    const out = new Float32Array(INPUT_W * INPUT_H * 3);
    const cx = (sw - 1) / 2;
    const cy = (sh - 1) / 2;

    let lumSum = 0;
    let p = 0;
    for (let y = 0; y < INPUT_H; y++) {
      const ny = (y / (INPUT_H - 1)) * (sh - 1) - cy;
      for (let x = 0; x < INPUT_W; x++) {
        const nx = (x / (INPUT_W - 1)) * (sw - 1) - cx;
        const sx = Math.round(applyRoll ? nx * cosA + ny * sinA + cx : nx + cx);
        const sy = Math.round(applyRoll ? -nx * sinA + ny * cosA + cy : ny + cy);
        if (sx >= 0 && sx < sw && sy >= 0 && sy < sh) {
          const si = (sy * sw + sx) * 4;
          const r = src[si];
          const g = src[si + 1];
          const b = src[si + 2];
          out[p++] = r;
          out[p++] = g;
          out[p++] = b;
          lumSum += 0.299 * r + 0.587 * g + 0.114 * b;
        } else {
          out[p++] = 0; out[p++] = 0; out[p++] = 0;
        }
      }
    }

    const meanB = Math.round(lumSum / (INPUT_W * INPUT_H));
    if (meanB < this.minBrightness || meanB > this.maxBrightness) {
      return {
        quality: {
          isUsable: false,
          freshnessMs: ageMs,
          brightness: meanB,
          brightnessOk: false,
          blurOk: true,
          rollCorrectedDeg: Math.round(correctedDeg * 10) / 10,
          pitchWarning: pitchDeg >= this.pitchWarningDeg,
          dropReason: meanB < this.minBrightness ? `too_dark(${meanB}/255)` : `too_bright(${meanB}/255)`,
        },
        input: null,
      };
    }

    return {
      quality: {
        isUsable: true,
        freshnessMs: Math.round(ageMs),
        brightness: meanB,
        brightnessOk: true,
        blurOk: true,
        rollCorrectedDeg: Math.round(correctedDeg * 10) / 10,
        pitchWarning: pitchDeg >= this.pitchWarningDeg,
        dropReason: null,
      },
      input: { width: INPUT_W, height: INPUT_H, tensorInput: out },
    };
  }
}
