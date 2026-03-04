"""Single-image inference CLI for dental classification."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

MODELS_DIR = Path("models")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["acceptable", "needs_review"]


def predict_pytorch(image_path):
    """Run inference with PyTorch ResNet50."""
    checkpoint = torch.load(MODELS_DIR / "pytorch_resnet50.pt", map_location="cpu", weights_only=False)
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    img = Image.open(image_path).convert("RGB")
    inp = transform(img).unsqueeze(0)

    with torch.no_grad():
        out = model(inp)
        probs = F.softmax(out, dim=1)
        pred_idx = probs.argmax(1).item()
        confidence = probs[0, pred_idx].item()

    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "model": "pytorch_resnet50",
        "probabilities": {
            "acceptable": round(probs[0, 0].item(), 4),
            "needs_review": round(probs[0, 1].item(), 4),
        },
    }


def predict_keras(image_path, model_name):
    """Run inference with a Keras model."""
    from tensorflow import keras

    model = keras.models.load_model(str(MODELS_DIR / f"{model_name}.keras"))

    img = Image.open(image_path).convert("RGB").resize((224, 224))
    img_arr = np.array(img, dtype=np.float32) / 255.0
    img_arr = (img_arr - IMAGENET_MEAN) / IMAGENET_STD
    img_batch = np.expand_dims(img_arr, 0)

    pred_prob = model.predict(img_batch, verbose=0)[0][0]
    pred_label = "needs_review" if pred_prob > 0.5 else "acceptable"
    confidence = pred_prob if pred_prob > 0.5 else 1 - pred_prob

    return {
        "prediction": pred_label,
        "confidence": round(float(confidence), 4),
        "model": model_name,
        "probabilities": {
            "acceptable": round(float(1 - pred_prob), 4),
            "needs_review": round(float(pred_prob), 4),
        },
    }


def export_torchscript():
    """Export PyTorch model to TorchScript for deployment."""
    print("Loading model...")
    checkpoint = torch.load(MODELS_DIR / "pytorch_resnet50.pt", map_location="cpu", weights_only=False)
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Tracing model...")
    example_input = torch.randn(1, 3, 224, 224)
    traced = torch.jit.trace(model, example_input)

    output_path = MODELS_DIR / "pytorch_resnet50_traced.pt"
    traced.save(str(output_path))
    print(f"TorchScript model saved to {output_path}")

    # Verify
    with torch.no_grad():
        orig_out = model(example_input)
        traced_out = traced(example_input)
        diff = (orig_out - traced_out).abs().max().item()
        print(f"Max output difference: {diff:.8f}")
        assert diff < 1e-5, "TorchScript output differs from original!"
        print("Verification passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dental image classifier inference")
    parser.add_argument("--image", type=str, help="Path to image file")
    parser.add_argument("--model", type=str, default="pytorch",
                        choices=["pytorch", "keras_cnn", "keras_resnet50"],
                        help="Model to use for inference")
    parser.add_argument("--export-torchscript", action="store_true",
                        help="Export PyTorch model to TorchScript")
    args = parser.parse_args()

    if args.export_torchscript:
        export_torchscript()
    elif args.image:
        if args.model == "pytorch":
            result = predict_pytorch(args.image)
        else:
            result = predict_keras(args.image, args.model)
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()
