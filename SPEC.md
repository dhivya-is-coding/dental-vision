# DentalVision: Dental Restoration Quality Classifier

Dental image classifier: acceptable vs. needs_review. PyTorch + HuggingFace primary model, Keras baseline, AWS Lambda deployment.

---

## Dataset

Use a publicly available dental or medical image dataset from Kaggle (search "dental X-ray classification" or "dental caries detection"). Fallback: any MedMNIST subset (dermamnist, retinamnist). Binary classification only.

**Preprocessing:**
- Resize to 224×224
- Normalize to ImageNet mean/std
- Augmentation: random horizontal flip, rotation ±15°, brightness/contrast jitter
- Split: 70/15/15 train/val/test

```
data/
├── raw/
├── processed/
├── train/
│   ├── acceptable/
│   └── needs_review/
├── val/
└── test/
```

---

## Models

### Primary: PyTorch + HuggingFace

- Use `timm` library: `timm.create_model('resnet50', pretrained=True, num_classes=2)`
- Freeze backbone, train classification head only
- Adam optimizer, lr=1e-4, cosine annealing scheduler
- Binary cross-entropy loss
- Early stopping on validation loss
- After initial training: unfreeze last 2 blocks, fine-tune at lr=1e-5
- Log training/validation loss curves

### Baseline 1: Keras Simple CNN

```python
keras.Sequential([
    Conv2D(32, 3, activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(),
    Conv2D(64, 3, activation='relu'),
    MaxPooling2D(),
    Conv2D(128, 3, activation='relu'),
    GlobalAveragePooling2D(),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
```

### Baseline 2: Keras + ResNet50 Transfer Learning

- `keras.applications.ResNet50(weights='imagenet', include_top=False)`
- Freeze base, add GlobalAveragePooling2D → Dropout(0.3) → Dense(1, sigmoid)

---

## Evaluation

Compute for all 3 models:
- Accuracy, Precision, Recall, F1
- Confusion matrix (seaborn heatmap)
- ROC curve + AUC
- Precision-Recall curve
- Inference latency (ms per image)

Save all plots to `results/`. Generate a comparison table.

---

## AWS Deployment

Deploy the PyTorch model as a serverless API:

```
[Client] → [API Gateway] → [Lambda Function] → [S3 (model weights)]
```

1. Export PyTorch model to TorchScript
2. Upload weights to S3
3. Lambda function: download model from S3 (cache in /tmp), accept base64 image, return prediction + confidence as JSON
4. Package as Docker container image (PyTorch exceeds 250MB Lambda limit)
5. API Gateway REST endpoint in front

Provide: `lambda_handler.py`, `Dockerfile`, `template.yaml` (SAM/CloudFormation).

If live deployment isn't possible, write all the code and document the architecture. The code and infra files should be complete and runnable.

---

## Repo Structure

```
dental-vision/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_keras_baseline.ipynb
│   └── 03_pytorch_training.ipynb
├── src/
│   ├── data/
│   │   ├── download.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── keras_cnn.py
│   │   ├── keras_transfer.py
│   │   └── pytorch_transfer.py
│   ├── training/
│   │   ├── train_keras.py
│   │   └── train_pytorch.py
│   ├── evaluation/
│   │   └── evaluate.py
│   └── inference/
│       └── predict.py
├── infrastructure/
│   ├── lambda_handler.py
│   ├── Dockerfile
│   └── template.yaml
├── results/
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── training_curves.png
└── models/
    └── .gitkeep
```

---

## README Requirements

The README must include:
1. Project name, one-line description, tech badges (Python, PyTorch, TensorFlow, AWS)
2. Architecture diagram (Mermaid or image) showing full pipeline
3. Results table: model | accuracy | F1 | AUC | inference latency
4. Key visuals: confusion matrix, ROC, training curves, sample predictions
5. Quick start: clone → install → download data → train → evaluate
6. AWS deployment section with architecture diagram
7. "What I'd do with more time" section: multi-class defect types, 3D mesh data, A/B testing, SageMaker Pipelines, CloudWatch monitoring

---

## Dependencies

```txt
torch>=2.0
torchvision
tensorflow>=2.12
keras
transformers
timm
scikit-learn
Pillow
numpy
pandas
matplotlib
seaborn
boto3
tqdm
```
