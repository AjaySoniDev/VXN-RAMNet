# VXN-RAMNet v1.0 — Final Implementation Blueprint (Clone-and-Build Guide)

**Document:** `VXN-RAMNet_v1_Implementation_Blueprint.md`  
**Date:** 31 December 2026  
**Purpose:** Complete, final, step-by-step engineering blueprint to **implement `VXN-RAMNet v1.0`** so that:
1. Anyone can **clone `VXN-RAMNet`** and use it standalone as a **research prototype** (live or offline replay).
2. It plugs **directly and cleanly** into the already-verified **VisionX V1 belt node** (`VisionX-Belt` AP · `192.168.4.1:8766` · `visionx-2`) and **Android companion app** (with **bone-conduction earphones**).

> **Locked Architecture Decisions (Final):**
> - **Embedding model ONLY:** Frozen **`EfficientNet-B0`** exported once to **`LiteRT` (TFLite) FP16** (`~8–9 MB`). **Zero object detection model** (no YOLO anywhere in V1 or V2).
> - **Exact VisionX V1 compatibility:** Direct `visionx-2` packet input (`640×480` JPEG at `2 FPS` + `100 Hz` IMU + optional V2 `VL53L0X` ToF distance).
> - **Real-world wearable tolerance:** Automatically handles **sloppy belt wearing** (slightly higher/lower, slightly tilted left/right) via gravity-based **"True Up"** turn tracking and **automatic roll-leveling** of camera frames.
> - **Clear, practical spec:** Zero mathematical formulas — written so you can build every file straight through from start to finish.

---

## Table of Contents

1. [Repository Strategy & Exact Folder Structure](#1-repository-strategy--exact-folder-structure)
2. [Environment Setup & Dependencies](#2-environment-setup--dependencies)
3. [Step 1 — Export One Canonical `EfficientNet-B0` LiteRT FP16 Model](#3-step-1--export-one-canonical-efficientnet-b0-litert-fp16-model)
4. [Step 2 — Implement Core Data Contracts (`contracts.py`)](#4-step-2--implement-core-data-contracts-contractspy)
5. [Step 3 — Implement Calibration & `visionx-2` Input Adapter (`adapters/`)](#5-step-3--implement-calibration--visionx-2-input-adapter-adapters)
6. [Step 4 — Implement Quality, Freshness & Tilt Auto-Leveling (`quality_gate.py`)](#6-step-4--implement-quality-freshness--tilt-auto-leveling-quality_gatepy)
7. [Step 5 — Implement the LiteRT Visual Embedding Reader (`encoder.py`)](#7-step-5--implement-the-litert-visual-embedding-reader-encoderpy)
8. [Step 6 — Implement Tilt-Proof IMU Motion Reader (`imu_kinematics.py`)](#8-step-6--implement-tilt-proof-imu-motion-reader-imu_kinematicspy)
9. [Step 7 — Implement Adaptive Route Memory Graph (`memory_graph.py`)](#9-step-7--implement-adaptive-route-memory-graph-memory_graphpy)
10. [Step 8 — Implement Online Causal Subsequence DTW (`online_dtw.py`)](#10-step-8--implement-online-causal-subsequence-dtw-online_dtwpy)
11. [Step 9 — Implement Honest Decision & Guidance Policy (`decision_policy.py`)](#11-step-9--implement-honest-decision--guidance-policy-decision_policypy)
12. [Step 10 — Implement Replayable Session Logger (`logger.py`)](#12-step-10--implement-replayable-session-logger-loggerpy)
13. [Step 11 — Implement Public Engine Facade (`engine.py`) & CLI (`cli.py`)](#13-step-11--implement-public-engine-facade-enginepy--clipy)
14. [Direct Integration Guide — Connecting to VisionX V1 Belt (Laptop & Android)](#14-direct-integration-guide--connecting-to-visionx-v1-belt-laptop--android)
15. [Mandatory Test & Verification Matrix](#15-mandatory-test--verification-matrix)
16. [Standalone Research Prototype — Benchmark & Ablation Suite](#16-standalone-research-prototype--benchmark--ablation-suite)
17. [Complete Build Order Checklist (Clone → Working V1)](#17-complete-build-order-checklist-clone--working-v1)
18. [VisionX V2 Plug-In (`VL53L0X` ToF Distance Safety)](#18-visionx-v2-plug-in-vl53l0x-tof-distance-safety)

---

## 1. Repository Strategy & Exact Folder Structure

Keep the **frozen offline `v0.4.0` baseline** untouched on a tag/branch (`v0.4.0-offline`) and build **`v1.0` streaming core** cleanly as the main installable package:

```text
VXN-RAMNet/
├── README.md                          # Clone-and-run quickstart + VisionX compatibility badge
├── pyproject.toml                     # Package metadata, extras: [litert], [visionx], [dev]
├── configs/
│   ├── default_v1.yaml                # Frozen default thresholds & timing settings
│   └── visionx_belt_v1.yaml           # Exact VisionX Pi AP defaults (192.168.4.1:8766)
├── models/
│   ├── export_efficientnet_b0.py      # One-time script: exports LiteRT FP16 + SHA-256 manifest
│   └── model_manifest.json            # Expected input size, color order, norm & SHA-256
├── src/vxn_ramnet/
│   ├── __init__.py                    # Exports VXNRamNet, SensorPacket, UserAction
│   ├── contracts.py                   # All schemas, enums & validation rules
│   ├── config.py                      # YAML config loader & strict validation
│   ├── calibration.py                 # Loads & applies visionx_calibration.json ONCE
│   ├── quality_gate.py                # Freshness, brightness, blur & auto roll-leveling
│   ├── encoder.py                     # Unified LiteRT FP16 EfficientNet-B0 wrapper
│   ├── imu_kinematics.py              # 0.5 s causal motion, gravity True-Up & turn detector
│   ├── memory_graph.py                # Adaptive keyframe graph (forward + reverse edges)
│   ├── online_dtw.py                  # Bounded causal DTW + turn-gated IMU cross-check
│   ├── decision_policy.py             # Ordered safety/abstention/guidance rules + hysteresis
│   ├── logger.py                      # Full replayable session logger (saves query embeddings!)
│   ├── engine.py                      # Public API: start_learning/learn/finish_learning/start_assist/assist
│   ├── adapters/
│   │   ├── visionx_tcp.py             # Direct client for VisionX-Belt (visionx-2 @ 192.168.4.1:8766)
│   │   └── replay_folder.py           # Offline replay client for recorded session folders
│   ├── evaluation/
│   │   ├── metrics.py                 # Selective risk, coverage, wrong-turn, latency, memory
│   │   └── ablations.py               # Runs A1–A5 cleanly from saved session logs
│   └── cli.py                         # Simple CLI: learn, assist, replay, verify, eval
├── android-contract/
│   ├── schema_examples/               # Exact sample SensorPacket, UserAction, RouteManifest JSON
│   ├── parity_vectors/                # 20 test images + reference embeddings for Android check
│   └── ANDROID_INTEGRATION.md         # Exact Kotlin/Java wiring & 3-channel TTS guide
├── tests/
│   ├── unit/                          # Contract, calibration, IMU, keyframe, DTW & policy tests
│   ├── integration/                   # Full learn -> save -> load -> assist -> replay tests
│   └── parity/                        # LiteRT vs reference embedding parity test
└── docs/
    ├── architecture.md
    └── research-protocol.md
```

---

## 2. Environment Setup & Dependencies

Target **Python 3.11 or 3.12** (works cleanly on Windows, Linux, and macOS).

| Dependency Group | Packages | Purpose |
|---|---|---|
| **Core Runtime** | `numpy`, `pillow`, `pyyaml`, `pydantic` | Fast array math, JPEG decode/rotate, strict configs & schemas |
| **LiteRT Inference** | `ai-edge-litert` *(or `tflite-runtime` / `tensorflow` on export machine)* | Runs the exact same `.tflite` model on laptop as Android |
| **Dev & Tests** | `pytest`, `ruff`, `mypy` | Automated verification & code quality |
| **Export Only (one-time)** | `tensorflow` (only needed when regenerating the `.tflite` file) | Converts frozen Keras `EfficientNetB0` → `LiteRT FP16` |

**Design rule:** Running `learn()`, `assist()`, `replay`, and all unit tests **never requires full TensorFlow** — only the tiny **`~8–9 MB` `.tflite` file** and lightweight LiteRT runtime.

---

## 3. Step 1 — Export One Canonical `EfficientNet-B0` LiteRT FP16 Model

This eliminates the old Keras vs. PyTorch split-brain forever.

### Exact Model Spec
- **Backbone:** Frozen ImageNet `EfficientNetB0` (no classification head, global average pooling output).
- **Input:** Single RGB image, resized to **`224 × 224`**, float32, exact preprocessing baked consistently inside or documented in `model_manifest.json`.
- **Output:** **`1,280`-number visual fingerprint**, scaled to unit length inside `encoder.py` (so comparisons are always fair regardless of brightness or scaling).
- **Quantization:** **FP16** (`~8–9 MB` file size — near-identical accuracy to FP32, roughly half the size, fast on Android).

### Mandatory Export Artifacts (`models/`)
1. `efficientnet_b0_embed_fp16.tflite` — committed via GitHub Release (or local assets; keep file hash pinned).
2. `model_manifest.json`:
   ```json
   {
     "model_name": "efficientnet_b0_embed_fp16",
     "format": "litert_tflite",
     "input_shape": [1, 224, 224, 3],
     "color_order": "RGB",
     "preprocessing": "raw_0_255_float32_builtin_keras_rescaling",
     "output_dim": 1280,
     "l2_normalize_output": true,
     "sha256": "<computed-at-export>"
   }
   ```
3. **`android-contract/parity_vectors/`:** Save **20 diverse corridor images** + their exact `.tflite` output vectors. Android must reproduce all 20 vectors within tiny floating-point tolerance before trusting any saved route!

> **Never mix routes created with different model hashes.** Every route manifest pins this `sha256`, and `start_assist()` refuses to load a mismatched route cleanly.

---

## 4. Step 2 — Implement Core Data Contracts (`contracts.py`)

Use strict validated dataclasses / Pydantic models with **zero silent defaults** on safety-critical fields.

### 4.1 `SensorPacket` (Input)
- `session_id` (string)
- `sequence` (non-negative int)
- `pi_timestamp_ns` (int — Pi monotonic clock)
- `receiver_timestamp_ns` (int — phone/laptop monotonic clock)
- `jpeg_bytes` (optional bytes — empty if no new camera frame on this tick)
- `frame_id` (optional int)
- `frame_extracted_ns` (optional int)
- `width`, `height` (default `640`, `480`)
- `imu_rows` (list of `[sample_id, pi_ns, ax, ay, az, gx, gy, gz]`)
- `imu_missing` (int)
- `imu_read_errors` (int)
- `camera_error` (optional string)
- `calibrated` (bool — adapter sets `true` after applying calibration once)
- `tof_distance_mm` (optional int — `null` in V1, populated in V2)
- `tof_status` (optional string — `"VALID"` / `"OUT_OF_RANGE"` / `"ERROR"` / `null`)

### 4.2 `UserAction` (Output)
- `action` (enum):
  - `CONTINUE_STRAIGHT`
  - `PREPARE_LEFT` / `PREPARE_RIGHT`
  - `TURN_LEFT` / `TURN_RIGHT`
  - `TURN_AROUND`
  - `ARRIVED`
  - `SLOW_DOWN_UNCERTAIN`
  - `STOP_OFF_ROUTE`
  - `STOP_OBSTACLE` *(V2 ToF)*
  - `STOP_SENSOR_FAULT`
- `spoken` (short 2–5 word string for TTS)
- `priority` (enum: `FAULT` · `SAFETY` · `ROUTE`)
- `status` (enum: `LEARNING` · `ON_ROUTE` · `UNCERTAIN` · `OFF_ROUTE` · `FAULT`)
- `route_id` (string)
- `direction_mode` (`"forward"` | `"reverse"`)
- `matched_edge_id` (optional string)
- `matched_node_id` (optional int)
- `progress_percent` (int `0–100`)
- `confidence_label` (`"HIGH"` | `"MEDIUM"` | `"LOW"` | `"NONE"`)
- `timestamp_ns` (int)
- `reason` (short plain-English explanation for logs)

### 4.3 `QualityReport` & `MotionSummary` (Internal)
- `QualityReport`: `is_usable`, `freshness_ms`, `brightness_ok`, `blur_ok`, `roll_corrected_deg`, `pitch_warning`, `drop_reason`
- `MotionSummary`: `motion_state` (`WALKING` | `STOPPED`), `turn_event` (`NONE` | `LEFT` | `RIGHT` | `TURNAROUND`), `delta_yaw_deg`, `gravity_unit`, `is_steady`, `sample_count`

---

## 5. Step 3 — Implement Calibration & `visionx-2` Input Adapter (`adapters/`)

### 5.1 `calibration.py`
Directly loads your verified **`VisionX/laptop-live/visionx_calibration.json`**:
- Verifies all 3 accelerometer bias, 3 accelerometer scale, and 3 gyroscope bias values are finite numbers.
- **Refuses to double-calibrate:** if `packet.calibrated` is already `true`, leaves values untouched.
- Applies calibration once, returns calibrated rows alongside original raw rows (so logs always preserve both!).

### 5.2 `adapters/visionx_tcp.py` (Direct VisionX V1 Belt Connector)
Matches your live **`visionx_server_v2.py`** protocol byte-for-byte:
- Default target: **`192.168.4.1:8766`** (the live `VisionX-Belt` AP).
- Reads 8-byte big-endian header (`json_len`, `jpeg_len`), enforces max size (`2 MB`), parses JSON strictly (rejects `NaN`/`Infinity`), validates JPEG start/end markers when non-empty.
- Validates contiguous `sequence`, matching `session`, consistent `imu_next_id` / `imu_missing`.
- **Bounded latest-packet buffer:** if inference falls behind, drops older camera frames (counting `dropped_stale_frames`), **but still keeps every IMU row** so turns are never lost!
- Clean reconnect handling: resets session cursor on disconnect without mixing old directions with new packets.

### 5.3 `adapters/replay_folder.py` (Offline Research & Regression)
Reads any saved session directory (`imu_raw_and_cal.csv`, `frames_index.csv`, `frames/*.jpg` or `embeddings_query.npz`) and yields `SensorPacket` objects in exact chronological order.
- Lets anyone reproduce **identical** `UserAction` logs with **no belt, no Pi, and no phone**.

---

## 6. Step 4 — Implement Quality, Freshness & Tilt Auto-Leveling (`quality_gate.py`)

Runs on **every** incoming packet before neural inference:

1. **Freshness / Fault Check:**
   - Reject if `camera_error` is non-null.
   - Reject if no valid packet arrived in `> 1.0 s`.
   - Flag severe IMU read-error bursts.
2. **Dark / Covered / Blank Check:**
   - Convert thumbnail to grayscale quickly; reject if extremely dark (lens covered/pocketed) or flat solid color (no visual detail).
3. **Motion-Blur / Gyro-Spike Check:**
   - If the `MotionSummary` shows a sharp sudden rotation/jolt right during this frame, flag `blur_ok = false` so blurry frames don't pollute route memory or cause false `"Off route"` alerts.
4. **Automatic Gravity Roll-Leveling (Sloppy-Wearing Support!):**
   - Uses the IMU's **gravity direction** and your saved `roll_sign` (`+1` or `-1` from the belt plate test) to compute the sideways roll tilt angle of the belt.
   - If the belt is hanging `5°–25°` crooked, **smoothly rotate the frame back to level** before passing it into `EfficientNet-B0`!
   - *(Use center-safe crop/padding so rotated corners don't leave giant jarring artifacts.)*
5. **Extreme Pitch Warning (Non-Blocking):**
   - If the belt is angled **sharply** at the floor or ceiling (beyond `~25°` for several seconds), set `pitch_warning = true` so the app can speak one calm setup hint (`"Belt angled down, tilt up slightly"`).

---

## 7. Step 5 — Implement the LiteRT Visual Embedding Reader (`encoder.py`)

- Loads `efficientnet_b0_embed_fp16.tflite` once at startup.
- Computes and stores the file's SHA-256 hash immediately.
- Exposes a single clean method: `encode(rgb_image) -> float32[1280]` (already unit-normalized).
- **Never** caches across different routes or mutates the model.
- Measures and returns inference time in milliseconds for live performance logging (`target: < 120 ms on phone, < 40 ms on laptop`).

---

## 8. Step 6 — Implement Tilt-Proof IMU Motion Reader (`imu_kinematics.py`)

Maintains a rolling buffer of calibrated IMU samples covering the **last `0.5 s` (strictly past-only — zero future samples!)**.

### Exact Outputs Every Tick
1. **Dynamic "True Up" Gravity Vector:**
   - Initialized during the first `1–2 s` of putting the belt on and gently refreshed during calm/standing moments.
   - Guarantees **tilt-proof operation** whether the belt sits straight, high, low, or `15°` crooked!
2. **Motion State (`WALKING` or `STOPPED`):**
   - Uses combined acceleration variation and gyroscope activity with a small confirmation delay (hysteresis) so standing still never flickers to `WALKING`.
3. **Horizontal Turn Tracking (`delta_yaw_deg` & `turn_event`):**
   - Tracks rotation strictly **around True Up** (ignores forward/backward bounce and sideways sway!).
   - Accumulates smooth turning angle during sustained rotation and emits discrete events:
     - **`NONE`** — straight walking or standing still
     - **`LEFT`** — clear sustained left turn (e.g., `> +35°`)
     - **`RIGHT`** — clear sustained right turn (e.g., `< -35°`)
     - **`TURNAROUND`** — clear sustained reversal (e.g., `> 140°`)
   - Short bumps/twitches are ignored via minimum duration + angle checks.
4. **Steadiness Flag (`is_steady`):**
   - Marks whether the frame is stable enough for full-confidence visual matching.

> **Explicitly excluded:** Zero centimeter-level linear displacement integration (removes all drift bugs from Checkpoint 05!).

---

## 9. Step 7 — Implement Adaptive Route Memory Graph (`memory_graph.py`)

Replaces hardcoded `1 junction / 2 branches` with a **general, compact, directed route graph** supporting routes of any length and any number of turns.

### 9.1 Saving Landmarks (Learning Mode)
Insert a new **landmark node** only when **at least one** of these occurs:
1. Visual similarity to the last saved landmark drops noticeably (default threshold: `0.85`).
2. Accumulated horizontal turn angle since the last saved landmark reaches **`25°`**.
3. A discrete turn event (`LEFT` / `RIGHT` / `TURNAROUND`) happens.
4. The user transitions from **`STOPPED` → `WALKING`** (captures pause points cleanly).

### 9.2 Landmark Node Data
- `node_id` (sequential integer)
- `edge_id` (segment ID, e.g. `"fwd_0"`, `"rev_0"`)
- `direction` (`"forward"` | `"reverse"`)
- `embedding` (stored as **half-precision `float16[1280]`** — cuts route size in half!)
- `gravity_unit` (3 floats)
- `accum_yaw_deg` (turn since previous node)
- `turn_tag` (`NONE` | `LEFT` | `RIGHT` | `TURNAROUND`)
- `motion_state` (`WALKING` | `STOPPED`)
- `elapsed_s` & `source_frame_id`

### 9.3 True 180° Return Support
- Offer two explicit edges inside the same route folder:
  - **`forward` edge:** Recorded walking Start → Destination.
  - **`reverse` edge (optional):** User turns around, taps **"Teach Return"**, walks Destination → Start.
- This completely solves opposite-heading backtracking on a waist belt without fake horizontal flipping!

### 9.4 On-Disk Format (`routes/<route_id>/`)
- `manifest.json` — route metadata, node counts, encoder SHA-256, calibration version, schema version (`"1.0.0"`).
- `nodes.json` — human-readable ordered landmark metadata.
- `embeddings.npz` — `float16` embedding matrix aligned 1-to-1 with `nodes.json`.
- `keyframes/` *(optional debug flag only; off by default for privacy & tiny size)*.

---

## 10. Step 8 — Implement Online Causal Subsequence DTW (`online_dtw.py`)

Runs strictly on **recent past-only frames** (bounded `6–10` frame window) against the selected route direction's landmarks — fast, constant-time per tick even on long routes!

### Step-by-Step Behavior
1. **Warmup / Initial Lock-On (first 3 usable frames):**
   - Compares broadly across the entire active edge to find where the user started (supports starting mid-route!).
2. **Ongoing Local Tracking:**
   - Searches a local window around the current matched landmark.
   - Allows staying on the same landmark (user paused or walking slowly) or advancing `1–3` landmarks per step (walking briskly), with a small skip/stay preference.
   - **Never** forces start or end endpoints.
3. **Turn-Gated IMU Double-Check:**
   - **Walking straight (`turn_event == NONE`):** Use **pure visual similarity** (zero IMU penalty — guarantees belt sway never hurts accuracy!).
   - **Clear turn occurring:** Cross-check IMU turn direction against the expected landmark turn tag. Matching turn lowers cost slightly; opposite turn (e.g., user turned `RIGHT` at a `LEFT` landmark) adds a strong mismatch penalty!
4. **Lost-Match & Automatic Relocalization:**
   - If similarity drops below the floor OR packet gap exceeds `1.5 s`, widen search back to the whole route edge and re-run 3-frame warmup before reporting high confidence again.
5. **Outputs to Policy:**
   - `best_node_id`, `best_similarity`, `second_best_similarity` (margin!), `match_span_nodes`, `is_warming_up`, `turn_conflict` (`bool`), `lookahead_turn` (checks `2–4` nodes ahead).

---

## 11. Step 9 — Implement Honest Decision & Guidance Policy (`decision_policy.py`)

Every packet tick evaluates these **ordered rules** (first match wins):

1. **System Fault?** (stale `> 1.0 s`, camera stopped, IMU broken) → **`STOP_SENSOR_FAULT`** (`FAULT`, **immediate**, no delay!)
2. **Obstacle Safety? (V2 ToF only)** (valid `tof_distance_mm < stop_threshold_mm`) → **`STOP_OBSTACLE`** (`SAFETY`, **immediate**, ignores route state!)
3. **Warming Up / Poor Visual Quality?** → **`SLOW_DOWN_UNCERTAIN`** (`ROUTE`)
4. **Turn Conflict Detected?** (map says `LEFT`, IMU clearly turned `RIGHT`) → **`TURN_AROUND`** or **`STOP_OFF_ROUTE`** (clear immediate correction cue!)
5. **Clearly Unfamiliar Across Streak?** (below unknown floor for `M` consecutive ticks, default `M = 3`) → **`STOP_OFF_ROUTE`** (`ROUTE`)
6. **Ambiguous / Low Margin?** (two route locations look too similar) → **`SLOW_DOWN_UNCERTAIN`** (`ROUTE`, honest abstention!)
7. **Confidently On Route:**
   - At final node → **`ARRIVED`**
   - At turn node → **`TURN_LEFT`** / **`TURN_RIGHT`**
   - `2–4` nodes before turn node → **`PREPARE_LEFT`** / **`PREPARE_RIGHT`**
   - Otherwise → **`CONTINUE_STRAIGHT`** (gentle reminder cooldown: e.g., every `8–12 s`, never every `0.5 s`)

**Anti-Chatter Hysteresis:**
- Require `2–3` consistent ticks before flipping ordinary route labels (`ON_ROUTE ↔ UNCERTAIN ↔ OFF_ROUTE`).
- **Never** delay `STOP_SENSOR_FAULT` or V2 `STOP_OBSTACLE`.

---

## 12. Step 10 — Implement Replayable Session Logger (`logger.py`)

Fixes the exact evidence gap from Checkpoint 05 — every session saves **everything needed for 100% exact offline replay**:

```text
sessions/<session_id>/
├── session_meta.json         # Device, OS, route_id, model SHA-256, calibration JSON snapshot
├── imu_raw_and_cal.csv       # Every IMU row (raw + calibrated) + pi_monotonic_ns
├── frames_index.csv          # frame_id, pi_ns, receiver_ns, quality_flag, roll_deg, dropped_flag
├── embeddings_query.npz      # ALL live visual fingerprints (float16) — exact replay!
├── actions.jsonl             # Every UserAction + similarity, margin, matched_node, latency_ms
└── frames/                   # Optional JPEGs (enabled for research, off for private field use)
```

---

## 13. Step 11 — Implement Public Engine Facade (`engine.py`) & CLI (`cli.py`)

### 13.1 Exact Python API
```python
from vxn_ramnet import VXNRamNet
from vxn_ramnet.adapters.visionx_tcp import stream_visionx_packets

engine = VXNRamNet.from_config("configs/visionx_belt_v1.yaml")

# Mode A: Teaching a route (Learning Mode)
engine.start_learning(route_id="corridor_01", direction="forward")
for pkt in stream_visionx_packets("192.168.4.1", 8766):
    event = engine.learn(pkt)
engine.finish_learning()

# Mode B: Guiding the user (Assist Mode)
engine.start_assist(route_id="corridor_01", direction="forward")
for pkt in stream_visionx_packets("192.168.4.1", 8766):
    action = engine.assist(pkt)
    print(action.priority, action.action, "->", action.spoken)
```

### 13.2 Minimal CLI Commands (`vxn-ramnet`)
- `vxn-ramnet verify-model` — checks `.tflite` SHA-256 and runs the 20-image parity vector suite.
- `vxn-ramnet learn --host 192.168.4.1 --route corridor_01 --direction forward`
- `vxn-ramnet assist --host 192.168.4.1 --route corridor_01 --direction forward`
- `vxn-ramnet replay --session sessions/<id> --route routes/corridor_01`
- `vxn-ramnet eval --manifest benchmarks/held_out.json --out reports/run_01`

---

## 14. Direct Integration Guide — Connecting to VisionX V1 Belt (Laptop & Android)

### 14.1 Laptop Live Integration (Immediate — No Android Needed Yet)
1. Connect laptop Wi-Fi to **`VisionX-Belt`** (`192.168.4.1`).
2. Copy `VisionX/laptop-live/visionx_calibration.json` into `configs/`.
3. Run `vxn-ramnet learn --host 192.168.4.1 --route test_corridor` while walking once.
4. Run `vxn-ramnet assist --host 192.168.4.1 --route test_corridor` while walking again (and test turning around with `--direction reverse`!).

### 14.2 Android Companion App Integration (`VisionX/android-app/`)
Implement these **6 tiny host components** in Kotlin/Java (all intelligence stays inside VXN-RAMNet!):

| Android Component | Exact Job |
|---|---|
| **1. `BeltConnection`** | Connects to **`VisionX-Belt`** hotspot, opens TCP `192.168.4.1:8766`, reads `visionx-2` binary framing, triggers `FAULT` if silent `> 1.0 s`. |
| **2. `LatestPacketQueue`** | 1–2 slot buffer dropping stale camera frames if busy, while preserving **all IMU rows**. |
| **3. `ImuCalibrator`** | Loads `visionx_calibration.json` from app assets and applies bias/scale once. |
| **4. `VXNRamNetRunner`** | Loads the **exact same `efficientnet_b0_embed_fp16.tflite`** via Google LiteRT + runs the ported `quality_gate`, `imu_kinematics`, `memory_graph`, `online_dtw`, and `decision_policy`. |
| **5. `SpeechArbiter`** | Enforces **`FAULT > SAFETY (V2) > ROUTE`**, cancels queued lower-priority TTS immediately on interruption or state change, verifies offline voice (`isNetworkConnectionRequired == false`), routes to **bone-conduction earphones**. |
| **6. `AccessibleUI`** | TalkBack-friendly giant buttons: **Connect Belt · Teach Route · Teach Return · Start Guiding · STOP**. |

**Mandatory Android Parity Gate:** Before walking with the phone, run the 20 images in `android-contract/parity_vectors/` through Android LiteRT and confirm they match the Python `.tflite` reference embeddings virtually identically.

---

## 15. Mandatory Test & Verification Matrix

| Test Suite | What It Must Prove |
|---|---|
| **Unit: `contracts`** | Rejects missing fields, non-finite numbers, invalid JPEG, duplicate timestamps |
| **Unit: `calibration`** | Refuses double-calibration; gravity on stationary belt `~9.81 m/s²`, gyro near `0.000` on all 3 axes |
| **Unit: `imu_kinematics`** | Detects `WALKING/STOPPED`, `LEFT/RIGHT/TURNAROUND` identically when tilted `15°` crooked |
| **Unit: `quality_gate`** | Rejects dark/covered/blurry frames; roll auto-leveling brings a `15°` tilted frame back upright |
| **Unit: `memory_graph`** | Compresses redundant frames; rejects loading routes with mismatched model SHA-256 |
| **Unit: `online_dtw`** | Strictly ignores future samples; handles fast/slow/paused walks; turn-gate catches wrong turn; straight walking ignores IMU noise |
| **Unit: `decision_policy`** | `FAULT` & V2 `SAFETY` fire immediately; `UNCERTAIN` abstains on tied scores; `OFF_ROUTE` fires on unknown scenes; anti-chatter cooldown works |
| **Integration: Full Loop** | `learn()` → save → load → `assist()` → replay saved `embeddings_query.npz` produces **identical** `UserAction` log |
| **Live Belt Test** | Real corridor walk (forward + reverse + pause + `15°` tilted belt + intentional off-route walk + disconnect/reconnect) |

---

## 16. Standalone Research Prototype — Benchmark & Ablation Suite

Run these **5 clean, reproducible comparisons** from saved session logs (no retraining needed!):

| Ablation | Comparison | Report Metrics |
|---|---|---|
| **A1 · Adaptive Keyframes** | Every frame vs. adaptive landmark graph | Memory (`KB`), latency (`ms`), accepted accuracy |
| **A2 · Turn-Gated IMU** | Visual-only vs. always-on IMU vs. **turn-gated IMU** | Wrong-turn rate, corridor-confusion rejection, consistency |
| **A3 · Selective Abstention** | Forced-choice vs. `ON_ROUTE / UNCERTAIN / OFF_ROUTE` | Accepted error rate, coverage (%), unknown false-accept rate |
| **A4 · Sloppy-Wearing & Conditions** | Level vs. `15°` tilted (with/without auto-leveling), higher/lower height, new day, lighting change, crowd | Match retention, reacquisition speed, off-route detection |
| **A5 · Laptop ↔ Android Parity** | Python LiteRT vs. Android LiteRT FP16 | Cosine agreement, `p95` packet-to-speech latency (`< 500 ms`), RAM, battery/hr |

**Strict Research Honesty Rules:**
- Separate **development**, **calibration**, and **final held-out test walks**.
- Preserve all failed runs, drops, and negative results.
- Always publish **coverage alongside accuracy**.

---

## 17. Complete Build Order Checklist (Clone → Working V1)

- [ ] **1.** Tag/freeze old offline code as `v0.4.0-offline`.
- [ ] **2.** Export **`efficientnet_b0_embed_fp16.tflite`** + `model_manifest.json` + 20 `parity_vectors/`.
- [ ] **3.** Implement `contracts.py`, `config.py`, `calibration.py`.
- [ ] **4.** Implement `adapters/visionx_tcp.py` & `adapters/replay_folder.py`.
- [ ] **5.** Implement `quality_gate.py` (including gravity roll auto-leveling).
- [ ] **6.** Implement `encoder.py` (LiteRT FP16 wrapper + SHA-256 verification).
- [ ] **7.** Implement `imu_kinematics.py` (tilt-proof gravity "True Up" + discrete turns).
- [ ] **8.** Implement `memory_graph.py` (adaptive landmarks + forward/reverse edges).
- [ ] **9.** Implement `online_dtw.py` (bounded causal window + turn-gated IMU check).
- [ ] **10.** Implement `decision_policy.py` (ordered rules + hysteresis + cooldowns).
- [ ] **11.** Implement `logger.py` (saves **all** live query embeddings!), `engine.py`, `cli.py`.
- [ ] **12.** Pass the full unit & integration test matrix.
- [ ] **13.** Walk **1 real indoor route** wearing the VisionX V1 belt (forward + return + sloppy tilt test) using laptop over `VisionX-Belt` AP.
- [ ] **14.** Build Android companion app V1 → pass 20-image parity gate → connect bone-conduction earphones → verify `< 500 ms` `p95` latency & clean disconnect alert.
- [ ] **15.** Enable **Read-Only OverlayFS** on Pi & run full `1200 mAh` battery runtime test.

---

## 18. VisionX V2 Plug-In (`VL53L0X` ToF Distance Safety)

Zero rewrite required inside `VXN-RAMNet v1.0`:
1. Attach `VL53L0X` to the Pi's existing 4 I²C pins (`0x29`, zero clash with `BMI270` `0x69`).
2. Populate the optional `tof` field in `visionx-2` packets.
3. `adapters/visionx_tcp.py` passes `tof_distance_mm` & `tof_status` straight into `SensorPacket`.
4. `decision_policy.py` rule #2 immediately triggers **`STOP_OBSTACLE`** (`SAFETY` priority) — **independent of route recognition** and **without any object detection model**.
5. Keep limitation documented: a single forward waist-height ToF beam does **not** detect stairs down, curbs, low floor obstacles, or overhead hazards.

---

*End of `VXN-RAMNet_v1_Implementation_Blueprint.md`.*
