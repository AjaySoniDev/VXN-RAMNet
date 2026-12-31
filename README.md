<h1 align="center">VXN-RAMNet</h1>

<p align="center">
  <strong>Causal Visual-Inertial Route-Memory Navigation Engine &amp; Research Prototype</strong><br>
  Hardware-agnostic, GPS-free, embedding-only route-memory architecture (<code>SensorPacket → UserAction</code>) using a frozen <strong>EfficientNet-B0 LiteRT FP16</strong> encoder, tilt-proof IMU turn detection, topological junction-ready memory, and fused online causal DTW.
</p>

<p align="center">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20prototype-brightgreen">
  <img alt="Model" src="https://img.shields.io/badge/encoder-EfficientNet--B0%20LiteRT%20FP16-blue">
  <img alt="Detection" src="https://img.shields.io/badge/object%20detection-none%20(embedding--only)-lightgrey">
  <img alt="Contract" src="https://img.shields.io/badge/contract-SensorPacket%20%E2%86%92%20UserAction-orange">
</p>

---

## Overview

**VXN-RAMNet** is an independent, hardware-agnostic research prototype built from scratch (zero legacy repo code). It powers **VisionX**, a wearable belt-mounted assistive navigation system, while remaining completely decoupled from any specific camera, IMU, or phone UI.

- **Input:** `SensorPacket` (synchronized camera JPEG + calibrated 100 Hz IMU samples + optional V2 ToF obstacle distance)
- **Output:** `UserAction` (spoken command, priority channel, route status, matched landmark, progress, visual similarity, heading error, DTW cost, latency)
- **Model:** Frozen `EfficientNet-B0` LiteRT FP16 embedding model (`8.12 MB`, `models/efficientnet_b0_embed_fp16.tflite`) — **zero object detection / YOLO**
- **Tilt-Proof Wearing Support:** Gravity-based **"True Up"** turn axis projection + automatic sideways camera **roll leveling**

![VXN-RAMNet Simple Architecture](diagrams/VXN-RAMNet_Simple_Architecture_DarkMono.png)

> **Boundary:** Experimental assistive navigation research prototype — **not** a certified medical device or replacement for a primary mobility aid.

---

## Repository Structure

```text
VXN-RAMNet/
├── .older/                            # Complete archived previous repository contents
├── README.md                          # Research prototype documentation
├── pyproject.toml                     # Python package metadata
├── live_test.py                       # Live VisionX-Belt AP verification & smoke tests
├── configs/
│   ├── default_v1.yaml                # Engine thresholds & causal window config
│   └── visionx_calibration.json       # Verified BMI270 3-axis calibration example
├── diagrams/
│   ├── VXN-RAMNet_Simple_Architecture_DarkMono.svg
│   └── VXN-RAMNet_Simple_Architecture_DarkMono.png
├── docs/
│   └── VXN-RAMNet_v1_Implementation_Blueprint.md
├── models/
│   ├── efficientnet_b0_embed_fp16.tflite   # Frozen 8.12 MB LiteRT FP16 encoder
│   ├── export_efficientnet_b0.py           # Reproducible export script
│   └── model_manifest.json                 # Pinned SHA-256 & input/output contract
├── src/vxn_ramnet/                    # Python reference implementation (v1.0)
│   ├── contracts.py                   # SensorPacket / UserAction / RouteMemory schemas
│   ├── calibration.py                 # Single-application 3-axis IMU calibration
│   ├── imu_kinematics.py              # Gravity "True Up" motion & turn tracking
│   ├── quality_gate.py                # Freshness, blur, brightness & roll leveling
│   ├── encoder.py                     # LiteRT FP16 embedding runner + L2 norm
│   ├── memory_graph.py                # Adaptive keyframe route memory builder
│   ├── online_dtw.py                  # Causal visual-inertial DTW matcher
│   ├── decision_policy.py             # P1 FAULT > P2 SAFETY (V2 ToF) > P3 ROUTE
│   ├── engine.py                      # Unified engine interface
│   ├── logger.py                      # Structured JSONL experiment logger
│   ├── cli.py                         # CLI runner
│   └── adapters/                      # visionx_tcp.py & replay_folder.py
├── android-contract/
│   ├── ANDROID_INTEGRATION.md         # Mobile integration specification
│   ├── schema_examples/               # SensorPacket & UserAction JSON examples
│   └── reference-ts-v2/               # Live-verified TypeScript mobile core (v2)
│       ├── imuKinematics.ts           # Gyro perpendicularity tilt rejection + 130° turnaround lock
│       ├── memoryGraph.ts             # Schema v2.0.0 junction detection + auto-reverse
│       ├── onlineDtw.ts               # Heading-fused causal DTW + 2-frame turn consensus
│       ├── decisionPolicy.ts          # Wrong-branch & 180° reversal priority policy
│       ├── qualityGate.ts             # Low-light (>=8/255) & roll-leveling gate
│       └── ...
└── tests/
    └── test_vxn_ramnet_v1.py          # Unit & integration test suite
```

---

## Core Pipeline

1. **Calibration (`calibration.py`):** Applies 3-axis accelerometer & gyroscope calibration exactly once.
2. **IMU Kinematics (`imu_kinematics.py` / `imuKinematics.ts`):** Tracks gravity **"True Up"** and motion (`WALKING` / `STOPPED`), rejects pitch/roll tilts (`v2`: `yawDominance >= 0.55`), and classifies settled turns (`LEFT`, `RIGHT`, `180° TURNAROUND`) without linear cm-distance integration.
3. **Quality Gate (`quality_gate.py`):** Checks freshness, motion blur, brightness, and automatically levels sideways camera roll.
4. **Embedding Encoder (`encoder.py`):** Runs frozen `EfficientNet-B0` LiteRT FP16 and L2-normalizes the 1280-D visual vector.
5. **Route Memory (`memory_graph.py`):** Saves adaptive keyframes (start, scene change, settled turn, resume walking) with `headingDeg`, `turnTag`, and (`v2`) auto-detected `junctions`.
6. **Causal DTW Matcher (`online_dtw.py`):** Aligns a past-only sliding window fusing visual cosine similarity, circular IMU heading alignment, discrete turns, and motion consistency.
7. **Decision Policy (`decision_policy.py`):** Emits a single actionable command respecting `FAULT > SAFETY (V2 ToF) > ROUTE`.

---

## Quick Start

### Python Live Check (Over `VisionX-Belt` AP)
```powershell
python live_test.py check --host 192.168.4.1 --seconds 15
```

### Offline Replay / Integration Tests
```powershell
python -c "import tests.test_vxn_ramnet_v1 as t; t.test_single_calibration(); t.test_tilt_proof_turns(); t.test_quality_gate(); t.test_end_to_end_pipeline(); print('ALL PASS')"
```

### Model Verification
- File: `models/efficientnet_b0_embed_fp16.tflite` (`8.12 MB`)
- SHA-256: see `models/model_manifest.json`
- Export script: `models/export_efficientnet_b0.py`

---

## Relationship to VisionX & Legacy Archive
- **VisionX** (`AjaySoniDev/VisionX`, private): Wearable belt hardware (Pi Zero 2 W, OV5647, BMI270 Nano, power/switch), Android companion app, and field tests.
- **VXN-RAMNet** (this repository): Standalone, publishable, hardware-agnostic route-memory engine and research prototype.
- **`.older/`:** Full unmodified archive of the previous repository contents, preserved for history and reference.
