"""AWS Lambda handler for dental image classification."""

import base64
import io
import json
import os

import boto3
import torch
from PIL import Image
from torchvision import transforms

MODEL_PATH = "/tmp/model.pt"
S3_BUCKET = os.environ.get("S3_BUCKET", "dental-vision-models")
MODEL_KEY = os.environ.get("MODEL_KEY", "pytorch_resnet50_traced.pt")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["acceptable", "needs_review"]

model = None


def load_model():
    """Download model from S3 and load it."""
    global model
    if model is not None:
        return model

    if not os.path.exists(MODEL_PATH):
        print(f"Downloading model from s3://{S3_BUCKET}/{MODEL_KEY}")
        s3 = boto3.client("s3")
        s3.download_file(S3_BUCKET, MODEL_KEY, MODEL_PATH)

    model = torch.jit.load(MODEL_PATH, map_location="cpu")
    model.eval()
    print("Model loaded successfully")
    return model


def preprocess_image(image_bytes):
    """Preprocess image bytes for inference."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return transform(img).unsqueeze(0)


def lambda_handler(event, context):
    """AWS Lambda entry point."""
    try:
        # Parse request body
        body = event.get("body", "")
        if event.get("isBase64Encoded", False):
            image_bytes = base64.b64decode(body)
        else:
            # Try to parse as JSON with base64 image field
            try:
                data = json.loads(body)
                image_bytes = base64.b64decode(data["image"])
            except (json.JSONDecodeError, KeyError):
                return {
                    "statusCode": 400,
                    "body": json.dumps({"error": "Request must contain base64-encoded image data"}),
                }

        # Load model
        model = load_model()

        # Preprocess and predict
        input_tensor = preprocess_image(image_bytes)

        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            pred_idx = probs.argmax(1).item()
            confidence = probs[0, pred_idx].item()

        result = {
            "prediction": CLASS_NAMES[pred_idx],
            "confidence": round(confidence, 4),
            "probabilities": {
                "acceptable": round(probs[0, 0].item(), 4),
                "needs_review": round(probs[0, 1].item(), 4),
            },
        }

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(result),
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)}),
        }


def test_local(image_path):
    """Test the handler locally without AWS."""
    global model

    # Load model directly instead of from S3
    model = torch.jit.load("models/pytorch_resnet50_traced.pt", map_location="cpu")
    model.eval()

    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    event = {
        "body": json.dumps({"image": image_b64}),
        "isBase64Encoded": False,
    }

    response = lambda_handler(event, None)
    print(f"Status: {response['statusCode']}")
    print(f"Body: {response['body']}")
    return response


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_local(sys.argv[1])
    else:
        print("Usage: python lambda_handler.py <image_path>")
