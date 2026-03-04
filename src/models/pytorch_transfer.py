"""PyTorch ResNet50 transfer learning model using timm."""

import torch
import torch.nn as nn
import timm


def build_pytorch_resnet50(num_classes=2):
    """Build a ResNet50 model with pretrained ImageNet weights."""
    model = timm.create_model('resnet50', pretrained=True, num_classes=num_classes)
    return model


def freeze_backbone(model):
    """Freeze all parameters except the classifier head."""
    for name, param in model.named_parameters():
        if 'fc' not in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Frozen backbone: {trainable:,} / {total:,} parameters trainable")


def unfreeze_last_n_blocks(model, n=2):
    """Unfreeze the last N ResNet blocks + classifier head."""
    # ResNet50 blocks: layer1, layer2, layer3, layer4
    blocks_to_unfreeze = [f'layer{i}' for i in range(5 - n, 5)]

    for name, param in model.named_parameters():
        if any(block in name for block in blocks_to_unfreeze) or 'fc' in name:
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Unfroze {blocks_to_unfreeze}: {trainable:,} / {total:,} parameters trainable")


def get_device():
    """Select best available device: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


if __name__ == "__main__":
    model = build_pytorch_resnet50()
    print(f"Model: {type(model).__name__}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {get_device()}")

    freeze_backbone(model)
    print()
    unfreeze_last_n_blocks(model, n=2)
