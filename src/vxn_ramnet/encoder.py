"""Unified LiteRT (TFLite) FP16 EfficientNet-B0 visual embedding reader."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image


class EmbeddingBackend(Protocol):
    model_sha256: str
    output_dim: int

    def encode(self, image: Image.Image) -> tuple[np.ndarray, float]:
        """Return (unit-normalized float32[output_dim], latency_ms)."""
        ...


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-8 or not np.isfinite(norm):
        raise ValueError("Encoder returned degenerate or non-finite embedding")
    return v / norm


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LiteRTEncoder:
    """Runs the single exported efficientnet_b0_embed_fp16.tflite model."""

    def __init__(
        self,
        model_path: str | Path,
        manifest_path: str | Path | None = None,
        input_size: tuple[int, int] = (224, 224),
        output_dim: int = 1280,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"LiteRT model not found: {self.model_path}. "
                "Run: python models/export_efficientnet_b0.py"
            )
        self.model_sha256 = file_sha256(self.model_path)
        self.input_size = input_size
        self.output_dim = output_dim

        if manifest_path is not None and Path(manifest_path).exists():
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            expected = manifest.get("sha256")
            if expected and expected != self.model_sha256:
                raise RuntimeError(
                    f"Model SHA-256 mismatch: expected {expected[:12]}..., got {self.model_sha256[:12]}..."
                )

        # Support either ai-edge-litert (new) or tflite-runtime / tensorflow fallback
        interpreter_cls = None
        try:
            from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]
            interpreter_cls = Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter  # type: ignore[import-not-found]
                interpreter_cls = Interpreter
            except ImportError:
                import tensorflow as tf  # type: ignore[import-not-found]
                interpreter_cls = tf.lite.Interpreter

        self._interpreter = interpreter_cls(model_path=str(self.model_path))
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()[0]
        self._output_details = self._interpreter.get_output_details()[0]

    def encode(self, image: Image.Image) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        rgb = image.convert("RGB").resize(self.input_size, Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)[np.newaxis, ...]  # raw 0..255 float32
        self._interpreter.set_tensor(self._input_details["index"], arr)
        self._interpreter.invoke()
        out = self._interpreter.get_tensor(self._output_details["index"])
        vec = l2_normalize(out)
        ms = (time.perf_counter() - t0) * 1000.0
        return vec, round(ms, 3)
