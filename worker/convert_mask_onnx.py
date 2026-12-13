#!/usr/bin/env python3
"""
Convert Apache 2.0 `selfie_multiclass_256x256.tflite` -> `.onnx` once so
`TorsoMaskBlender` runs on ONNXRuntime-GPU / TensorRT FP16 (<1.5 ms on 2nd CUDA stream
instead of ~49 ms on virtualized RunPod CPU!).

Usage:
  python3 worker/convert_mask_onnx.py --checkpoints-dir /workspace/checkpoints
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def convert_tflite_to_onnx(tflite_path: Path, onnx_path: Path) -> bool:
    if onnx_path.is_file() and onnx_path.stat().st_size > 100_000:
        print(f"[OK] ONNX mask model already exists: {onnx_path}")
        return True
    if not tflite_path.is_file():
        print(f"[SKIP] TFLite model not found at {tflite_path}")
        return False

    try:
        import tflite2onnx  # type: ignore

        print(f"[INFO] Converting {tflite_path} -> {onnx_path} via tflite2onnx...")
        tflite2onnx.convert(str(tflite_path), str(onnx_path))
        if onnx_path.is_file() and onnx_path.stat().st_size > 100_000:
            # Verify ONNX model opens cleanly
            try:
                import onnxruntime as ort  # type: ignore

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                print(
                    f"[OK] Verified ONNX mask model: input={sess.get_inputs()[0].shape} "
                    f"output={sess.get_outputs()[0].shape}"
                )
            except Exception as verify_exc:
                print(f"[WARN] ONNX verification warning (removing broken file): {verify_exc}")
                onnx_path.unlink(missing_ok=True)
                return False
            return True
    except ImportError:
        print("[INFO] tflite2onnx not installed; skipping automatic .tflite -> .onnx conversion.")
    except Exception as exc:
        print(f"[WARN] tflite2onnx conversion skipped: {exc}")
        onnx_path.unlink(missing_ok=True)

    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert selfie_multiclass_256x256.tflite to ONNX for GPU")
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path(os.getenv("CHECKPOINTS_DIR", "/workspace/checkpoints")),
    )
    args = parser.parse_args()
    tflite_path = args.checkpoints_dir / "selfie_multiclass_256x256.tflite"
    onnx_path = args.checkpoints_dir / "selfie_multiclass_256x256.onnx"
    return 0 if convert_tflite_to_onnx(tflite_path, onnx_path) else 1


if __name__ == "__main__":
    sys.exit(main())
