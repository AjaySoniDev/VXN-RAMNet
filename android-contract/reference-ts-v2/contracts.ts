export type DirectionMode = 'forward' | 'reverse';
export type MotionState = 'STOPPED' | 'WALKING';
export type TurnEvent = 'NONE' | 'LEFT' | 'RIGHT' | 'TURNAROUND';
export type TurnConfidence = 'NONE' | 'CONFIRMED';
export type Priority = 'FAULT' | 'SAFETY' | 'ROUTE';
export type RouteStatus = 'LEARNING' | 'ON_ROUTE' | 'UNCERTAIN' | 'OFF_ROUTE' | 'FAULT';

export type ActionKind =
  | 'CONTINUE_STRAIGHT'
  | 'PREPARE_LEFT'
  | 'PREPARE_RIGHT'
  | 'TURN_LEFT'
  | 'TURN_RIGHT'
  | 'TURN_AROUND'
  | 'ARRIVED'
  | 'SLOW_DOWN_UNCERTAIN'
  | 'STOP_OFF_ROUTE'
  | 'STOP_OBSTACLE'
  | 'STOP_SENSOR_FAULT';

export interface ImuRow {
  sampleId: number;
  piNs: number;
  ax: number;
  ay: number;
  az: number;
  gx: number;
  gy: number;
  gz: number;
}

export interface SensorPacket {
  sessionId: string;
  sequence: number;
  piTimestampNs: number;
  receiverTimestampMs: number;
  imuRows: ImuRow[];
  jpegBytes: Uint8Array | null;
  frameId: number | null;
  frameExtractedNs: number | null;
  width: number;
  height: number;
  imuMissing: number;
  imuReadErrors: number;
  cameraError: string | null;
  calibrated: boolean;
  tofDistanceMm: number | null;
  tofStatus: 'VALID' | 'OUT_OF_RANGE' | 'ERROR' | null;
}

export interface QualityReport {
  isUsable: boolean;
  freshnessMs: number;
  brightness: number | null;
  brightnessOk: boolean;
  blurOk: boolean;
  rollCorrectedDeg: number;
  pitchWarning: boolean;
  dropReason: string | null;
}

export interface MotionSummary {
  motionState: MotionState;
  turnEvent: TurnEvent;          // Final resolved turn (never "TURNING") for builder/DTW
  displayTurn: TurnEvent;        // Held final resolved turn for crisp UI readout
  turnConfidence: TurnConfidence;
  deltaYawDeg: number;
  completedTurnDeg: number;
  headingDeg: number;
  gravityUnit: [number, number, number];
  isSteady: boolean;
  sampleCount: number;
  gyroRmsRadS: number;
  accelStdMS2: number;
}

export interface UserAction {
  action: ActionKind;
  spoken: string;
  priority: Priority;
  status: RouteStatus;
  routeId: string;
  directionMode: DirectionMode;
  matchedEdgeId: string | null;
  matchedNodeId: number | null;
  totalNodes: number;
  progressPercent: number;
  confidenceLabel: 'HIGH' | 'MEDIUM' | 'LOW' | 'NONE';
  timestampNs: number;
  reason: string;
  shouldSpeak: boolean;
  similarity: number | null;
  margin: number | null;
  dtwCost: number | null;
  headingErrorDeg: number | null;
  imuTurn: TurnEvent;
  latencyMs: number | null;
}

export interface KeyframeNode {
  nodeId: number;
  edgeId: string;
  direction: DirectionMode;
  turnTag: TurnEvent;
  outgoingHint?: TurnEvent;
  motionState: MotionState;
  accumYawDeg: number;
  headingDeg: number;
  turnAngleDeg: number;
  gravityUnit: [number, number, number];
  timestampNs: number;
  sourceFrameId: number | null;
  embedding: number[]; // unit-normalized 1280-D float vector
}

export interface JunctionBranch {
  edgeId: string;
  direction: DirectionMode;
  nodeId: number;
  outgoingHeadingDeg: number;
  turnTag: TurnEvent;
}

export interface JunctionNode {
  junctionId: string;
  branches: JunctionBranch[];
}

export interface RouteMemory {
  schemaVersion: string;
  routeId: string;
  modelSha256: string;
  nodes: KeyframeNode[];
  junctions?: JunctionNode[];
  savedUtc: string;
}

export const PRIMARY_ROUTE_ID = 'primary_route';

export function formatTurnLabel(turn: TurnEvent, deg?: number): string {
  if (turn === 'TURNAROUND') return '180°';
  if (turn === 'LEFT') return deg && Math.abs(deg) > 0 ? `LEFT ${Math.round(Math.abs(deg))}°` : 'LEFT';
  if (turn === 'RIGHT') return deg && Math.abs(deg) > 0 ? `RIGHT ${Math.round(Math.abs(deg))}°` : 'RIGHT';
  return 'STRAIGHT';
}

export const SPOKEN_PHRASES: Record<ActionKind, string> = {
  CONTINUE_STRAIGHT: 'Go straight',
  PREPARE_LEFT: 'Left turn ahead',
  PREPARE_RIGHT: 'Right turn ahead',
  TURN_LEFT: 'Turn left',
  TURN_RIGHT: 'Turn right',
  TURN_AROUND: 'Turn around, 180 degrees',
  ARRIVED: 'You have arrived',
  SLOW_DOWN_UNCERTAIN: 'Uncertain, walk slowly',
  STOP_OFF_ROUTE: 'Off route, please pause',
  STOP_OBSTACLE: 'Stop, obstacle ahead',
  STOP_SENSOR_FAULT: 'Sensor disconnected, pause',
};
