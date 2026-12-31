<h1 align="center">VXN-RAMNet</h1>

<p align="center">
  <strong>VisionX Routine Adaptive Memory Network</strong><br>
  An offline camera-based visual route-memory research core for constrained backtracking and branch-recognition experiments — with deterministic sampling, checksummed artifacts, abstention logic, and 11-method evaluation harnesses.
</p>

<p align="center">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20prototype-blue">
  <img alt="Version" src="https://img.shields.io/badge/version-0.4.0-purple">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-green">
  <img alt="Vision" src="https://img.shields.io/badge/vision-OpenCV%20%2B%20EfficientNetB0-orange">
  <img alt="Coverage" src="https://img.shields.io/badge/coverage%20gate-80%25-success">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#what-this-repo-contains">Contents</a> ·
  <a href="#features">Features</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#trust-boundaries--claim-boundaries">Boundaries</a> ·
  <a href="#reproduction">Reproduction</a>
</p>

---

## Overview

**VXN-RAMNet** (`vxn-ramnet` v0.4.0) is the implemented offline research core behind the broader VisionX route-memory concept.

A completed teaching video is converted into a structured five-component visual memory (common path, junction, first branch, turnaround/backtrack region, and second branch). A completed query video is then compared against that memory to produce:

- a **known branch** result;
- an **uncertainty / abstention** result; or
- an **unknown-route** result.

```text
Enrollment:
  Teaching video → validate & sample → EfficientNetB0 / cached descriptors
    → constrained revisit / turnaround inference → versioned five-component route memory

Recognition:
  Query video → validate & sample → original + horizontally flipped descriptors
    → window-to-component evidence → branch aggregation → known / uncertain / unknown
    → versioned report + diagnostics
```

> **Boundary:** VXN-RAMNet is a constrained visual route-memory research prototype — **not** an arbitrary route planner and **not** a certified assistive mobility aid. It uses no GPS input or installed route markers, but prior route enrollment is required.

---

## What This Repo Contains

| Area | What is included |
|---|---|
| Core package (`src/vxn_ramnet/`) | Modular installable Python package: `algorithms/`, `config/`, `core/`, `evaluation/`, `io/`, `memory/`, `observability/`, `pipeline/`, `reporting/`, `schemas/`, `vision/`, `cli.py`, `recognition.py`, and `py.typed`. |
| Local demo UI (`apps/`) | Optional Streamlit interface (`apps/streamlit_app.py`) for research/demo workflows. |
| Evaluation &amp; benchmarks (`benchmarks/`, `evidence/`) | Declared/checksummed manifests, retained evaluation outputs, and indexed diagnostic JSON bundles (consolidating 516 per-query window diagnostic files losslessly). |
| Configuration &amp; schemas (`configs/`, `src/vxn_ramnet/schemas/`) | Pydantic and JSON-schema-backed contracts and configuration validation. |
| Documentation (`docs/`) | Architecture, `artifact-contract.md`, `benchmark-results.md`, `claim-evidence-matrix.md`, `evaluation-plan.md`, `evidence-storage.md`, `reproduction.md`, `safety-and-limitations.md`, `technical-debt.md`, and `visionx-status.json`. |
| Research &amp; scripts (`research/`, `scripts/`) | Historical notebooks and supporting utility/migration scripts. |
| Tests &amp; quality gates (`tests/`, `pyproject.toml`) | Unit, integration, and regression tests (`pytest`), branch coverage (`fail_under = 80`), `ruff`, `mypy`, and locked dependency files under `requirements/`. |
| Release metadata | `CHANGELOG.md`, `CITATION.cff`, `CONTRIBUTING.md`, `ROADMAP.md`, `SECURITY.md`, `RELEASE_MANIFEST.json`, `MANIFEST.in`, and `LICENSE`. |

---

## Features

| Area | Current Implementation |
|---|---|
| Offline route memory | Build and query a structured five-component visual route representation from completed videos. |
| Deterministic sampling | Frame selection preserves source indices and nominal timing metadata. |
| Optional encoder path | Frozen Keras/TensorFlow EfficientNetB0 descriptor extraction (`vision` extra) with loaded-weight hashing and parity checks, plus cached/vector evaluation paths. |
| Shared pure API | Pure route-learning and recognition logic drives both video orchestration and evaluation. |
| Multi-window &amp; flip-aware evidence | Reuses frame-independent component evidence across overlapping windows with both original and horizontally flipped query descriptors. |
| Abstention / unknown handling | Returns uncertain or unknown instead of forcing a branch label. |
| Artifact &amp; resume integrity | JSON/NPZ pairing, dimensions, labels, and checksums validated; resume cache identity binds source, input, model, dependency, and config state. |
| CLI entrypoint | `vxn-ramnet` console script (`vxn_ramnet.cli:main`). |
| Multi-method evaluation | 11 baseline, policy, and reference methods with explicit denominators, coverage-conditioned error, macro F1, unknown ranking, event errors, and raw repeat timings. |
| Quality gates | Python 3.11/3.12 (`>=3.11,<3.13`), `pytest` with branch coverage (`>= 80%`), `ruff`, `mypy`, and PEP 517 build metadata. |

---

## Architecture

```mermaid
flowchart LR
  V["Completed Teaching Video"] --> F["Validate & Deterministic Sample"]
  F --> E["EfficientNetB0 / Cached Descriptors"]
  E --> L["Constrained Revisit / Turnaround Inference"]
  L --> M["Five-Component Route Memory"]

  Q["Completed Query Video"] --> QE["Original + Flipped Descriptors"]
  QE --> R["Window-to-Component Evidence"]
  M --> R

  R --> D["Known / Uncertain / Unknown"]
  D --> A["Versioned Reports + Checksummed Evidence"]
```

---

## Current Scope vs. Broader VisionX Target

| Layer | Status | Boundary |
|---|---|---|
| Offline Python video pipeline | Implemented | Works on completed video or cached descriptor inputs. |
| Constrained route-memory model | Implemented research logic | Fixed backtracking/branch experiment; not arbitrary graph navigation. |
| Uncertainty / abstention | Implemented experimental logic | Thresholds are not calibrated safety probabilities. |
| CLI &amp; optional Streamlit UI | Implemented | Local research/demo interfaces (`apps/streamlit_app.py`). |
| Cached / vector evaluation | Implemented | Diagnostic/reproducibility evidence (no TensorFlow required). |
| Real encoder path | Optional (`vision` extra) | Requires `tensorflow>=2.18,<2.21`. |
| Live mobile route guidance | Not established | Outside the current validated core. |
| IMU / ultrasonic / ToF sensor fusion | Proposed target | Not part of the implemented baseline. |
| Certified assistive navigation | Not claimed | Requires independent safety and field validation. |

---

## Evaluation

The evaluator (`vxn-ramnet evaluate`) compares 11 method families instead of reporting a single isolated score:

- VXN default, reference window recomputation, disjoint best-window, legacy overlap/best;
- original-only, no temporal prior, fixed-label baselines;
- global centroid, last-frame nearest neighbor, mean nearest neighbor, DTW-style suffix comparison.

Reports record explicit denominators, coverage-conditioned accepted error, known-class macro F1 (accounting for abstentions), unknown ranking / false acceptance where defined, event-location errors, repeated timings, and `null` for unsupported metrics.

**Scientific boundary:** retained outputs are **diagnostic research evidence**, not proof of representative held-out navigation accuracy. Establishing scientific validity requires independent routes/sessions, leakage-controlled splits, independent event annotations, calibration, device-level latency, environmental diversity, and field trials.

---

## Trust Boundaries & Claim Boundaries

1. **Branch A/B labels** identify experimental branch order — they do not inherently mean "left" or "right."
2. **Enrollment required** — "no GPS input" does not mean "no prior route knowledge."
3. **Diagnostic vs. generalization evidence** — synthetic/vector stress cases test mechanism behavior, not real-world camera generalization.
4. **Hardware timings** — desktop/cached timings do not transfer to mobile or wearable latency.
5. **Engineering vs. scientific validity** — passing `pytest`, `ruff`, `mypy`, and the 80% branch-coverage gate establishes software discipline, not navigation safety.

---

## Structure

```text
VXN-RAMNet/
├── apps/
│   └── streamlit_app.py          # Optional local Streamlit demo UI
├── benchmarks/                   # Evaluation manifests
├── configs/                      # Configuration files
├── data/                         # Research/cached data
├── docs/                         # Architecture, contracts, audits & reproduction guides
├── evidence/                     # Retained evaluation & indexed diagnostic JSON bundles
├── requirements/                 # Locked environment requirements (core-dev.lock, etc.)
├── research/                     # Historical notebooks
├── scripts/                      # Maintenance & lossless migration scripts
├── src/vxn_ramnet/               # Installable Python package (v0.4.0)
├── tests/                        # Unit, integration & regression tests
├── CHANGELOG.md                  # Release & unreleased notes
├── CITATION.cff                  # Citation metadata
├── LICENSE                       # MIT License
├── pyproject.toml                # Package, extras, pytest, coverage, ruff & mypy config
└── README.md                     # Project documentation
```

---

## Reproduction

Requires Python **3.11** or **3.12**:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

python -m pip install -r requirements/core-dev.lock
python -m pip install --no-deps -e .
```

Run the cached core tests (with branch coverage gate `>= 80%`) and evaluation:

```bash
python -m pytest -m "not vision" --cov=vxn_ramnet

vxn-ramnet evaluate \
  --manifest benchmarks/manifests/notebook04.json \
  --output evidence/reproduced-notebook04 \
  --repeats 5 \
  --warmups 1
```

Optional dependency groups in `pyproject.toml`: `vision` (TensorFlow), `ui` (Streamlit), `research` (JupyterLab, matplotlib, pandas, scikit-learn, tqdm), and `dev` (build, mypy, pytest, pytest-cov, ruff, types-PyYAML).

---

## Important Notes

- Schema version stays `1.0.0` with additive provenance fields; legacy resume identity is intentionally rejected.
- Config relative roots resolve from the config file location.
- See [`docs/reproduction.md`](docs/reproduction.md), [`docs/claim-evidence-matrix.md`](docs/claim-evidence-matrix.md), and [`docs/safety-and-limitations.md`](docs/safety-and-limitations.md) for deep technical details.

---

## License

Released under the [MIT License](LICENSE).
