import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.utils.prune as prune

from .model import CURRENCY_CLASSES, SalapiMultiTaskNet


def apply_magnitude_pruning(model: torch.nn.Module, amount: float = 0.2) -> torch.nn.Module:
    """Apply L1 unstructured weight pruning to Conv2d and Linear layers."""
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return model


def export_to_onnx(model: torch.nn.Module, onnx_path: Path, img_size: int = 224) -> None:
    """Export PyTorch multi-task model to ONNX."""
    model.eval()
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["boxes", "cls_logits", "auth_logit"],
        opset_version=13,
        do_constant_folding=True,
    )


def convert_saved_model_to_int8_tflite(
    saved_model_dir: Path,
    tflite_out_path: Path,
    representative_samples: np.ndarray,
) -> None:
    """
    Convert a TensorFlow SavedModel into an INT8 quantized .tflite model.
    `representative_samples` should have shape (N, H, W, 3) float32 in [0.0, 1.0].
    """
    import tensorflow as tf

    def rep_dataset():
        for idx in range(len(representative_samples)):
            yield [representative_samples[idx : idx + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.float32

    tflite_bytes = converter.convert()
    tflite_out_path.write_bytes(tflite_bytes)


def main():
    parser = argparse.ArgumentParser(description="Prune and export SALAPI model to ONNX / TFLite")
    parser.add_argument("--ckpt", type=Path, default=Path("salapi/models/salapi_multitask_fp32.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("salapi/models"))
    parser.add_argument("--prune-amount", type=float, default=0.2)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument(
        "--saved-model-dir",
        type=Path,
        default=None,
        help="Optional TF SavedModel directory (converted from ONNX) to quantize into .tflite",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = SalapiMultiTaskNet(num_classes=len(CURRENCY_CLASSES))

    if args.ckpt.exists():
        ckpt = torch.load(args.ckpt, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.ckpt}")
    else:
        print("Checkpoint not found; exporting freshly initialized model weights.")

    model = apply_magnitude_pruning(model, amount=args.prune_amount)
    pruned_pt_path = args.out_dir / "salapi_multitask_pruned.pt"
    torch.save(model.state_dict(), pruned_pt_path)
    print(f"Saved pruned checkpoint: {pruned_pt_path}")

    onnx_path = args.out_dir / "salapi_multitask.onnx"
    export_to_onnx(model, onnx_path, img_size=args.img_size)
    print(f"Exported ONNX model: {onnx_path}")

    if args.saved_model_dir and args.saved_model_dir.exists():
        rep_data = np.random.rand(20, args.img_size, args.img_size, 3).astype(np.float32)
        tflite_path = args.out_dir / "salapi_multitask_int8.tflite"
        convert_saved_model_to_int8_tflite(args.saved_model_dir, tflite_path, rep_data)
        print(f"Exported INT8 TFLite model: {tflite_path}")


if __name__ == "__main__":
    main()