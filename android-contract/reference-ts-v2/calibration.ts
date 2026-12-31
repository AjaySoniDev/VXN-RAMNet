import { SensorPacket } from './contracts';
import defaultCal from '../../assets/visionx_calibration.json';

export interface CalibrationConfig {
  sensor: string;
  accelerometer_bias: [number, number, number];
  accelerometer_scale: [number, number, number];
  gyroscope_bias: [number, number, number];
  gravity_reference: number;
}

export class ImuCalibrator {
  private readonly cfg: CalibrationConfig;

  constructor(cfg?: CalibrationConfig) {
    this.cfg = cfg ?? (defaultCal as unknown as CalibrationConfig);
  }

  /** Apply calibration ONCE — never double-calibrate. */
  applyPacket(packet: SensorPacket): SensorPacket {
    if (packet.calibrated) return packet;
    const ab = this.cfg.accelerometer_bias;
    const asc = this.cfg.accelerometer_scale;
    const gb = this.cfg.gyroscope_bias;

    const rows = packet.imuRows.map((r) => ({
      ...r,
      ax: (r.ax - ab[0]) * asc[0],
      ay: (r.ay - ab[1]) * asc[1],
      az: (r.az - ab[2]) * asc[2],
      gx: r.gx - gb[0],
      gy: r.gy - gb[1],
      gz: r.gz - gb[2],
    }));
    return { ...packet, imuRows: rows, calibrated: true };
  }
}
