"""Comprehensive evaluation of all trained models."""

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TEST_DIR = Path("data/test")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["acceptable", "needs_review"]


def load_test_images():
    """Load all test images and labels."""
    images = []
    labels = []
    paths = []
    for label_idx, label_name in enumerate(CLASS_NAMES):
        label_dir = TEST_DIR / label_name
        for img_path in sorted(label_dir.glob("*")):
            images.append(img_path)
            labels.append(label_idx)
            paths.append(img_path)
    return images, np.array(labels), paths


# === PyTorch model evaluation ===

def load_pytorch_model():
    """Load trained PyTorch ResNet50."""
    checkpoint = torch.load(MODELS_DIR / "pytorch_resnet50.pt", map_location="cpu", weights_only=False)
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_pytorch(model, image_paths):
    """Run PyTorch model on test images, return predictions and probabilities."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    all_probs = []
    all_preds = []

    with torch.no_grad():
        for img_path in image_paths:
            img = Image.open(img_path).convert("RGB")
            inp = transform(img).unsqueeze(0)
            out = model(inp)
            probs = F.softmax(out, dim=1)
            pred = probs.argmax(1).item()
            all_probs.append(probs[0, 1].item())  # P(needs_review)
            all_preds.append(pred)

    return np.array(all_preds), np.array(all_probs)


def measure_latency_pytorch(model, n_runs=50):
    """Measure inference latency for PyTorch model."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Use a sample image
    sample_path = sorted((TEST_DIR / "acceptable").glob("*"))[0]
    img = Image.open(sample_path).convert("RGB")
    inp = transform(img).unsqueeze(0)

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            model(inp)

    # Measure
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            model(inp)
            end = time.perf_counter()
            times.append((end - start) * 1000)

    return np.mean(times), np.std(times)


# === Keras model evaluation ===

def load_keras_model(name):
    """Load a trained Keras model."""
    import tensorflow as tf
    from tensorflow import keras
    model = keras.models.load_model(str(MODELS_DIR / f"{name}.keras"))
    return model


def predict_keras(model, image_paths):
    """Run Keras model on test images."""
    import tensorflow as tf

    all_probs = []
    all_preds = []

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB").resize((224, 224))
        img_arr = np.array(img, dtype=np.float32) / 255.0
        img_arr = (img_arr - IMAGENET_MEAN) / IMAGENET_STD
        img_batch = np.expand_dims(img_arr, 0)

        pred_prob = model.predict(img_batch, verbose=0)[0][0]
        all_probs.append(pred_prob)
        all_preds.append(1 if pred_prob > 0.5 else 0)

    return np.array(all_preds), np.array(all_probs)


def measure_latency_keras(model, n_runs=50):
    """Measure inference latency for Keras model."""
    sample_path = sorted((TEST_DIR / "acceptable").glob("*"))[0]
    img = Image.open(sample_path).convert("RGB").resize((224, 224))
    img_arr = np.array(img, dtype=np.float32) / 255.0
    img_arr = (img_arr - IMAGENET_MEAN) / IMAGENET_STD
    img_batch = np.expand_dims(img_arr, 0)

    # Warmup
    for _ in range(5):
        model.predict(img_batch, verbose=0)

    # Measure
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        model.predict(img_batch, verbose=0)
        end = time.perf_counter()
        times.append((end - start) * 1000)

    return np.mean(times), np.std(times)


# === Plotting ===

def plot_confusion_matrix(y_true, y_pred, model_name):
    """Generate and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix: {model_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"confusion_matrix_{model_name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_curves(results):
    """Plot ROC curves for all models on one figure."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    for (name, data), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(data["y_true"], data["probs"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_pr_curves(results):
    """Plot Precision-Recall curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    for (name, data), color in zip(results.items(), colors):
        precision, recall, _ = precision_recall_curve(data["y_true"], data["probs"])
        ax.plot(recall, precision, color=color, linewidth=2, label=name)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — All Models")
    ax.legend(loc="lower left")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves():
    """Plot training loss curves from saved histories."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    history_files = {
        "Keras CNN": "history_keras_cnn.json",
        "Keras ResNet50": "history_keras_resnet50.json",
        "PyTorch ResNet50": "history_pytorch.json",
    }
    colors = ["#FF9800", "#4CAF50", "#2196F3"]

    for (name, fname), color in zip(history_files.items(), colors):
        path = RESULTS_DIR / fname
        if not path.exists():
            continue
        with open(path) as f:
            history = json.load(f)

        if "stage1_train_loss" in history:
            # PyTorch format
            train_loss = history["stage1_train_loss"] + history["stage2_train_loss"]
            val_loss = history["stage1_val_loss"] + history["stage2_val_loss"]
            train_acc = history["stage1_train_acc"] + history["stage2_train_acc"]
            val_acc = history["stage1_val_acc"] + history["stage2_val_acc"]
        else:
            train_loss = history.get("loss", [])
            val_loss = history.get("val_loss", [])
            train_acc = history.get("accuracy", [])
            val_acc = history.get("val_accuracy", [])

        epochs = range(1, len(train_loss) + 1)
        axes[0].plot(epochs, train_loss, color=color, linestyle="--", alpha=0.7)
        axes[0].plot(epochs, val_loss, color=color, linewidth=2, label=f"{name}")
        axes[1].plot(epochs, train_acc, color=color, linestyle="--", alpha=0.7)
        axes[1].plot(epochs, val_acc, color=color, linewidth=2, label=f"{name}")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].legend()

    plt.suptitle("Training Curves (dashed=train, solid=val)", fontsize=12)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_all():
    """Run full evaluation pipeline."""
    RESULTS_DIR.mkdir(exist_ok=True)
    sns.set_style("whitegrid")

    print("Loading test data...")
    image_paths, y_true, _ = load_test_images()
    print(f"Test set: {len(y_true)} images (acceptable={sum(y_true==0)}, needs_review={sum(y_true==1)})")

    results = {}
    comparison_rows = []

    # === PyTorch ResNet50 ===
    print("\nEvaluating PyTorch ResNet50...")
    pt_model = load_pytorch_model()
    pt_preds, pt_probs = predict_pytorch(pt_model, image_paths)
    pt_latency_mean, pt_latency_std = measure_latency_pytorch(pt_model)

    results["PyTorch ResNet50"] = {"y_true": y_true, "preds": pt_preds, "probs": pt_probs}
    plot_confusion_matrix(y_true, pt_preds, "pytorch_resnet50")
    comparison_rows.append({
        "Model": "PyTorch ResNet50",
        "Accuracy": accuracy_score(y_true, pt_preds),
        "Precision": precision_score(y_true, pt_preds, zero_division=0),
        "Recall": recall_score(y_true, pt_preds, zero_division=0),
        "F1": f1_score(y_true, pt_preds, zero_division=0),
        "AUC": roc_auc_score(y_true, pt_probs),
        "Latency (ms)": f"{pt_latency_mean:.1f} ± {pt_latency_std:.1f}",
    })
    print(f"  Accuracy: {accuracy_score(y_true, pt_preds):.3f}, AUC: {roc_auc_score(y_true, pt_probs):.3f}, Latency: {pt_latency_mean:.1f}ms")

    # === Keras CNN ===
    print("\nEvaluating Keras CNN...")
    kcnn_model = load_keras_model("keras_cnn")
    kcnn_preds, kcnn_probs = predict_keras(kcnn_model, image_paths)
    kcnn_latency_mean, kcnn_latency_std = measure_latency_keras(kcnn_model)

    results["Keras CNN"] = {"y_true": y_true, "preds": kcnn_preds, "probs": kcnn_probs}
    plot_confusion_matrix(y_true, kcnn_preds, "keras_cnn")
    comparison_rows.append({
        "Model": "Keras CNN",
        "Accuracy": accuracy_score(y_true, kcnn_preds),
        "Precision": precision_score(y_true, kcnn_preds, zero_division=0),
        "Recall": recall_score(y_true, kcnn_preds, zero_division=0),
        "F1": f1_score(y_true, kcnn_preds, zero_division=0),
        "AUC": roc_auc_score(y_true, kcnn_probs),
        "Latency (ms)": f"{kcnn_latency_mean:.1f} ± {kcnn_latency_std:.1f}",
    })
    print(f"  Accuracy: {accuracy_score(y_true, kcnn_preds):.3f}, AUC: {roc_auc_score(y_true, kcnn_probs):.3f}, Latency: {kcnn_latency_mean:.1f}ms")

    # === Keras ResNet50 ===
    print("\nEvaluating Keras ResNet50...")
    kres_model = load_keras_model("keras_resnet50")
    kres_preds, kres_probs = predict_keras(kres_model, image_paths)
    kres_latency_mean, kres_latency_std = measure_latency_keras(kres_model)

    results["Keras ResNet50"] = {"y_true": y_true, "preds": kres_preds, "probs": kres_probs}
    plot_confusion_matrix(y_true, kres_preds, "keras_resnet50")
    comparison_rows.append({
        "Model": "Keras ResNet50",
        "Accuracy": accuracy_score(y_true, kres_preds),
        "Precision": precision_score(y_true, kres_preds, zero_division=0),
        "Recall": recall_score(y_true, kres_preds, zero_division=0),
        "F1": f1_score(y_true, kres_preds, zero_division=0),
        "AUC": roc_auc_score(y_true, kres_probs),
        "Latency (ms)": f"{kres_latency_mean:.1f} ± {kres_latency_std:.1f}",
    })
    print(f"  Accuracy: {accuracy_score(y_true, kres_preds):.3f}, AUC: {roc_auc_score(y_true, kres_probs):.3f}, Latency: {kres_latency_mean:.1f}ms")

    # === Cross-model plots ===
    print("\nGenerating comparison plots...")
    plot_roc_curves(results)
    plot_pr_curves(results)
    plot_training_curves()

    # === Comparison table ===
    df = pd.DataFrame(comparison_rows)
    df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    print(f"\n{'='*70}")
    print("MODEL COMPARISON")
    print(f"{'='*70}")
    print(df.to_string(index=False))
    print(f"\nResults saved to {RESULTS_DIR}/")
    print(f"  - confusion_matrix_*.png (3 files)")
    print(f"  - roc_curve.png")
    print(f"  - pr_curve.png")
    print(f"  - training_curves.png")
    print(f"  - model_comparison.csv")


if __name__ == "__main__":
    evaluate_all()
