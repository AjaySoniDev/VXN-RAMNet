#!/usr/bin/env python3
"""One-time exporter: frozen ImageNet EfficientNet-B0 -> LiteRT (TFLite) FP16 + manifest.

Requires optional export dependency:
    python -m pip install ".[export]"
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
MODEL_PATH = OUT_DIR / "efficientnet_b0_embed_fp16.tflite"
MANIFEST_PATH = OUT_DIR / "model_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    import tensorflow as tf

    print("Building frozen EfficientNet-B0 feature extractor (224x224 RGB -> 1280-D)...")
    model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
        pooling="avg",
    )
    model.trainable = False

    print("Converting to LiteRT (TFLite) FP16...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()

    MODEL_PATH.write_bytes(tflite_bytes)
    digest = sha256_file(MODEL_PATH)

    manifest = {
        "model_name": "efficientnet_b0_embed_fp16",
        "format": "litert_tflite",
        "input_shape": [1, 224, 224, 3],
        "color_order": "RGB",
        "preprocessing": "raw_0_255_float32_builtin_keras_rescaling",
        "output_dim": 1280,
        "l2_normalize_output": True,
        "size_bytes": len(tflite_bytes),
        "sha256": digest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {MODEL_PATH} ({len(tflite_bytes) / 1e6:.2f} MB)")
    print(f"SHA-256: {digest}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
