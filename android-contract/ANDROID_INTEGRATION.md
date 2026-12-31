# VXN-RAMNet v1.0 → Android Integration Contract (VisionX V1)

Use this document to wire the **Android companion app** directly to the already-verified **VisionX V1 belt (`VisionX-Belt` AP · `192.168.4.1:8766`)** and the exact same **`efficientnet_b0_embed_fp16.tflite`** model.

> **Zero object detection model (no YOLO).** Only **`efficientnet_b0_embed_fp16.tflite`** (`8.12 MB`) runs on the phone.

---

## 1. Files to Copy Into Android `app/src/main/assets/`
| File | Source Path | Purpose |
|---|---|---|
| `efficientnet_b0_embed_fp16.tflite` | `models/efficientnet_b0_embed_fp16.tflite` | Frozen `EfficientNet-B0` FP16 (`224×224` RGB → `1280`-D float32) |
| `model_manifest.json` | `models/model_manifest.json` | SHA-256 hash (`5f36fac06819c8a0...`) to verify model identity |
| `visionx_calibration.json` | `configs/visionx_calibration.json` | Full-precision `BMI270` 3-axis calibration (applied **once** on phone) |
| `default_v1.yaml` | `configs/default_v1.yaml` | Frozen thresholds, cooldowns & DTW parameters |

---

## 2. Exact `visionx-2` TCP Stream Spec
- **Wi-Fi Hotspot:** `VisionX-Belt` (private WPA2 AP hosted by Pi Zero 2 W)
- **Endpoint:** TCP `192.168.4.1:8766`
- **Packet framing (every `500 ms` / `2 FPS`):**
  1. `4 bytes` big-endian uint32: `json_len` (max `2,000,000`)
  2. `4 bytes` big-endian uint32: `jpeg_len` (`0` if no new unique frame, max `2,000,000`)
  3. `json_len bytes`: UTF-8 JSON metadata (`protocol == "visionx-2"`, `calibrated == false`)
  4. `jpeg_len bytes`: Raw `640×480` JPEG bytes
- **Stale/Disconnect Watchdog:** If no valid packet arrives for **`> 1.0 s`** OR `camera_error != null` → emit **`STOP_SENSOR_FAULT`** immediately and flush all queued speech!

---

## 3. Android Architecture (6 Minimal Components)
1. **`BeltConnection`** (Background I/O thread) — Connects to `192.168.4.1:8766`, reads frames, logs raw stream, updates watchdog.
2. **`LatestPacketQueue`** (`1–2` slot buffer) — If inference is busy, drops older camera frames **but always keeps every IMU row** so turns are never missed.
3. **`ImuCalibrator`** — Loads `visionx_calibration.json` once. Subtracts accel bias, multiplies accel scale, subtracts gyro bias per axis. **Never double-calibrate.**
4. **`LiteRTEncoder`** — Loads `efficientnet_b0_embed_fp16.tflite` with Google LiteRT (`org.tensorflow.lite` / `com.google.ai.edge.litert`). Input: raw `0..255` float32 RGB `[1, 224, 224, 3]`. Output: `1280`-D float32 vector → **L2-normalize to unit length**.
5. **`VXNRamNetEngine`** — Direct 1-to-1 port of:
   - `quality_gate.py` (freshness, dark/blank/blur, gravity roll auto-leveling)
   - `imu_kinematics.py` (0.5 s causal window, gravity "True Up", `WALKING/STOPPED`, `LEFT/RIGHT/TURNAROUND`)
   - `memory_graph.py` (adaptive landmarks, `forward` & `reverse` edges, `float16` embeddings)
   - `online_dtw.py` (bounded 8-frame causal subsequence DTW, turn-gated IMU cross-check)
   - `decision_policy.py` (ordered rules: `FAULT > SAFETY (V2) > TURN_CONFLICT > OFF_ROUTE > UNCERTAIN > ON_ROUTE`)
6. **`SpeechArbiter` + Offline `TextToSpeech`** — Enforces **`P1 FAULT > P2 SAFETY (V2 ToF) > P3 ROUTE`**, calls `tts.stop()` / `QUEUE_FLUSH` immediately on priority override or state change, verifies offline local voice (`!voice.isNetworkConnectionRequired`), plays through **bone-conduction earphones**.

---

## 4. Accessible UI Screen (Minimum V1 Controls)
Large, high-contrast, TalkBack-labeled buttons:
- **Connect Belt** (shows live status: `Connected 100 Hz / 2 FPS` or `Disconnected`)
- **Teach Route (Forward)** / **Teach Return (Reverse)**
- **Start Guiding** (choose saved route + direction)
- **Repeat Status**
- **Giant STOP Button** (cancels speech immediately & saves session log)

---

## 5. V2 ToF Plug-In (Zero App Rewrite)
When you attach the **`VL53L0X`** (`I2C 0x29`) to the belt in V2, parse the optional `tof: { distance_mm, status }` field from `visionx-2` JSON and trigger **`STOP_OBSTACLE`** (`"Stop, obstacle ahead"`, Priority **`SAFETY`**) whenever `status == "VALID"` and `distance_mm < 700`.
