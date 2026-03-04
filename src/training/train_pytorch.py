"""Training script for PyTorch ResNet50 with two-stage fine-tuning."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.pytorch_transfer import (
    build_pytorch_resnet50,
    freeze_backbone,
    get_device,
    unfreeze_last_n_blocks,
)

TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms():
    """Get train and val/test transforms."""
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, val_transform


def get_class_weights(train_dir, device):
    """Compute class weights from training distribution."""
    # ImageFolder sorts classes alphabetically: acceptable=0, needs_review=1
    acceptable = len(list((train_dir / "acceptable").glob("*")))
    needs_review = len(list((train_dir / "needs_review").glob("*")))
    total = acceptable + needs_review
    weights = torch.tensor([total / (2 * acceptable), total / (2 * needs_review)], device=device)
    print(f"Class weights: acceptable={weights[0]:.3f}, needs_review={weights[1]:.3f}")
    return weights


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch, return average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="  Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Evaluate model, return average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="  Val  ", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def train_stage(model, train_loader, val_loader, criterion, optimizer, scheduler,
                device, epochs, patience, stage_name):
    """Run a training stage with early stopping."""
    best_val_loss = float('inf')
    best_model_state = None
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'lr': []}

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if scheduler:
            scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        improved = "✓" if val_loss < best_val_loss else ""
        print(f"  [{stage_name}] Epoch {epoch}/{epochs} | "
              f"Train: {train_loss:.4f} ({train_acc:.1%}) | "
              f"Val: {val_loss:.4f} ({val_acc:.1%}) | "
              f"LR: {current_lr:.6f} {improved}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping after {epoch} epochs (patience={patience})")
                break

    if best_model_state:
        model.load_state_dict(best_model_state)
    return history


def train(epochs_stage1, epochs_stage2, batch_size, lr_stage1, lr_stage2, seed):
    """Run full two-stage training."""
    set_seed(seed)
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    device = get_device()
    print(f"\nDevice: {device}")

    # Data
    train_transform, val_transform = get_transforms()
    train_dataset = datasets.ImageFolder(str(TRAIN_DIR), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(VAL_DIR), transform=val_transform)

    print(f"Classes: {train_dataset.classes}")
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # MPS compatibility: num_workers=0, pin_memory=False
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)

    # Model
    model = build_pytorch_resnet50(num_classes=2)
    model = model.to(device)

    # Class weights
    class_weights = get_class_weights(TRAIN_DIR, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # === Stage 1: Frozen backbone, train head ===
    print(f"\n{'='*60}")
    print("Stage 1: Training classifier head (backbone frozen)")
    print(f"{'='*60}")
    freeze_backbone(model)

    optimizer1 = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_stage1,
    )
    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=epochs_stage1)

    history1 = train_stage(
        model, train_loader, val_loader, criterion, optimizer1, scheduler1,
        device, epochs=epochs_stage1, patience=5, stage_name="Stage 1",
    )

    # === Stage 2: Unfreeze last 2 blocks, fine-tune ===
    print(f"\n{'='*60}")
    print("Stage 2: Fine-tuning last 2 blocks")
    print(f"{'='*60}")
    unfreeze_last_n_blocks(model, n=2)

    optimizer2 = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_stage2,
    )
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=epochs_stage2)

    history2 = train_stage(
        model, train_loader, val_loader, criterion, optimizer2, scheduler2,
        device, epochs=epochs_stage2, patience=3, stage_name="Stage 2",
    )

    # Save model
    model_path = MODELS_DIR / "pytorch_resnet50.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': train_dataset.classes,
    }, model_path)
    print(f"\nModel saved to {model_path}")

    # Save combined history
    combined_history = {}
    for key in history1:
        combined_history[f'stage1_{key}'] = history1[key]
        combined_history[f'stage2_{key}'] = history2[key]

    history_path = RESULTS_DIR / "history_pytorch.json"
    with open(history_path, 'w') as f:
        json.dump(combined_history, f, indent=2)
    print(f"Training history saved to {history_path}")

    # Summary
    best_s1_val = min(history1['val_loss'])
    best_s2_val = min(history2['val_loss'])
    best_s1_acc = max(history1['val_acc'])
    best_s2_acc = max(history2['val_acc'])
    print(f"\n{'='*60}")
    print("Training Summary")
    print(f"{'='*60}")
    print(f"Stage 1 best: val_loss={best_s1_val:.4f}, val_acc={best_s1_acc:.1%}")
    print(f"Stage 2 best: val_loss={best_s2_val:.4f}, val_acc={best_s2_acc:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PyTorch dental classifier")
    parser.add_argument("--epochs-stage1", type=int, default=15, help="Epochs for stage 1")
    parser.add_argument("--epochs-stage2", type=int, default=10, help="Epochs for stage 2")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Stage 1 learning rate")
    parser.add_argument("--lr2", type=float, default=1e-5, help="Stage 2 learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train(args.epochs_stage1, args.epochs_stage2, args.batch_size, args.lr, args.lr2, args.seed)
