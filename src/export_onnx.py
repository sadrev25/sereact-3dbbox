"""
export_onnx.py

Exports the trained BBoxNet checkpoint to ONNX format, then verifies
correctness by running the same input through both PyTorch and ONNX
Runtime and comparing outputs numerically.

Why this matters: the .onnx file is a self-contained, framework-agnostic
model file -- runnable via ONNX Runtime, TensorRT, or other deployment
tools without needing this repo's Python source or even PyTorch
installed. Useful for anyone wanting to deploy the trained model
(e.g. on a robot's onboard compute) without the full training codebase.

Run with:
    python3 -m src.export_onnx
"""

import torch
import numpy as np
import onnxruntime as ort

from src.model import BBoxNet


CHECKPOINT_PATH = "outputs/checkpoints/best_model.pt"
ONNX_PATH = "outputs/checkpoints/best_model.onnx"
NUM_POINTS = 1024
IN_DIM = 3  # xyz-only, matching the final submitted model (RGB was tested but not used)


def main():
    # Load the trained model on CPU -- ONNX export is simplest/most
    # portable done from CPU, and inference-time deployment targets
    # (robots, embedded devices) are commonly CPU anyway.
    model = BBoxNet(in_dim=IN_DIM)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.4f})")

    # Dummy input matching the real input shape: (batch, num_points, in_dim).
    # Using batch=1 as the export trace, but marking batch dim as dynamic
    # below so the exported model can accept any batch size at inference.
    dummy_input = torch.randn(1, NUM_POINTS, IN_DIM)

    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        input_names=["points"],
        output_names=["center", "dims_raw", "rot_6d"],
        dynamic_axes={
            "points": {0: "batch_size"},
            "center": {0: "batch_size"},
            "dims_raw": {0: "batch_size"},
            "rot_6d": {0: "batch_size"},
        },
        opset_version=17,
    )
    print(f"Exported ONNX model to {ONNX_PATH}")

    # --- Verification: same input through PyTorch and ONNX Runtime ---
    verify_input = torch.randn(4, NUM_POINTS, IN_DIM)  # different batch size than export trace, tests dynamic_axes

    with torch.no_grad():
        torch_center, torch_dims_raw, torch_rot_6d = model(verify_input)

    ort_session = ort.InferenceSession(ONNX_PATH)
    ort_inputs = {"points": verify_input.numpy()}
    ort_center, ort_dims_raw, ort_rot_6d = ort_session.run(None, ort_inputs)

    center_diff = np.abs(torch_center.numpy() - ort_center).max()
    dims_diff = np.abs(torch_dims_raw.numpy() - ort_dims_raw).max()
    rot_diff = np.abs(torch_rot_6d.numpy() - ort_rot_6d).max()

    print("\n=== PyTorch vs ONNX Runtime verification (batch_size=4, different from export trace) ===")
    print(f"Max center diff  : {center_diff:.8f}")
    print(f"Max dims_raw diff: {dims_diff:.8f}")
    print(f"Max rot_6d diff  : {rot_diff:.8f}")

    tolerance = 1e-4
    if max(center_diff, dims_diff, rot_diff) < tolerance:
        print(f"\nPASSED -- ONNX outputs match PyTorch within tolerance ({tolerance}).")
    else:
        print(f"\nWARNING -- differences exceed tolerance ({tolerance}), investigate before trusting the export.")


if __name__ == "__main__":
    main()
