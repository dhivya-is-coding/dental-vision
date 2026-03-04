# DentalVision: Dental Restoration Quality Classifier

Binary dental X-ray classifier that categorizes dental images as **acceptable** or **needs_review** using deep learning.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00)
![AWS Lambda](https://img.shields.io/badge/AWS-Lambda-FF9900)

---

## Architecture

```mermaid
graph LR
    A[Kaggle Dataset] --> B[Preprocessing]
    B --> C[Train/Val/Test Split]
    C --> D1[Keras CNN]
    C --> D2[Keras ResNet50]
    C --> D3[PyTorch ResNet50]
    D1 --> E[Evaluation]
    D2 --> E
    D3 --> E
    E --> F[Results & Plots]
    D3 --> G[TorchScript Export]
    G --> H[AWS Lambda + API Gateway]
```

## Results

| Model | Accuracy | Precision | Recall | F1 | AUC | Latency (ms) |
|-------|----------|-----------|--------|------|------|-------------|
| PyTorch ResNet50 | 0.462 | 0.518 | 0.659 | 0.580 | 0.494 | 23.1 ± 1.5 |
| Keras CNN | 0.564 | 0.564 | 1.000 | 0.721 | 0.400 | 20.2 ± 0.9 |
| Keras ResNet50 | 0.590 | 0.597 | 0.841 | 0.698 | 0.493 | 37.8 ± 5.3 |

> **Note**: Performance is limited by the small dataset (517 total images, 361 training). All models hover near chance-level AUC, indicating the dataset is challenging for binary classification from panoramic X-ray crops. With a larger, higher-quality dataset, transfer learning models would significantly outperform the baseline CNN. See [What I'd Do With More Time](#what-id-do-with-more-time).

### Key Visualizations

| Confusion Matrix (Keras ResNet50) | ROC Curves | Training Curves |
|:-:|:-:|:-:|
| ![Confusion Matrix](results/confusion_matrix_keras_resnet50.png) | ![ROC](results/roc_curve.png) | ![Training](results/training_curves.png) |

## Quick Start

### Prerequisites
- Python 3.10+
- [Kaggle API token](https://www.kaggle.com/settings) (for dataset download)
- Apple Silicon Mac (MPS) or NVIDIA GPU recommended

### Setup

```bash
git clone https://github.com/yourusername/dental-vision.git
cd dental-vision

python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Download & Preprocess Data

```bash
python src/data/download.py
python src/data/preprocessing.py
```

### Train Models

```bash
# Keras baselines
python src/training/train_keras.py --model cnn --epochs 30
python src/training/train_keras.py --model resnet50 --epochs 30

# PyTorch primary model (two-stage fine-tuning)
python src/training/train_pytorch.py --epochs-stage1 15 --epochs-stage2 10
```

### Evaluate

```bash
python src/evaluation/evaluate.py
```

### Single Image Prediction

```bash
python src/inference/predict.py --image path/to/xray.jpg --model pytorch
```

Output:
```json
{
  "prediction": "needs_review",
  "confidence": 0.85,
  "model": "pytorch_resnet50"
}
```

---

## AWS Deployment

The PyTorch model is packaged for serverless deployment on AWS Lambda.

```mermaid
graph LR
    A[Client] -->|POST /predict| B[API Gateway]
    B --> C[Lambda Function]
    C -->|Load model| D[S3 Model Weights]
    C -->|Return JSON| B
    B --> A
```

### Components

- **Lambda Function**: Docker container with PyTorch CPU inference
- **API Gateway**: REST endpoint accepting base64-encoded images
- **S3**: Model weights storage (TorchScript format)
- **SAM Template**: Infrastructure as Code (`infrastructure/template.yaml`)

### Deploy

```bash
# Export model to TorchScript
python src/inference/predict.py --export-torchscript

# Deploy with AWS SAM
./infrastructure/deploy.sh
```

### Test the API

```bash
IMAGE_B64=$(base64 -i path/to/xray.jpg)
curl -X POST $API_URL \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$IMAGE_B64\"}"
```

---

## Project Structure

```
dental-vision/
├── README.md
├── requirements.txt
├── SPEC.md                          # Project specification
├── notebooks/
│   └── 01_data_exploration.ipynb    # Data analysis & visualization
├── src/
│   ├── data/
│   │   ├── download.py              # Kaggle dataset download
│   │   └── preprocessing.py         # Binary classification preprocessing
│   ├── models/
│   │   ├── keras_cnn.py             # Simple CNN baseline
│   │   ├── keras_transfer.py        # Keras ResNet50 transfer learning
│   │   └── pytorch_transfer.py      # PyTorch ResNet50 (primary)
│   ├── training/
│   │   ├── train_keras.py           # Keras training script
│   │   └── train_pytorch.py         # PyTorch two-stage fine-tuning
│   ├── evaluation/
│   │   └── evaluate.py              # Comprehensive model evaluation
│   └── inference/
│       └── predict.py               # Single-image prediction CLI
├── infrastructure/
│   ├── lambda_handler.py            # AWS Lambda handler
│   ├── Dockerfile                   # Lambda container image
│   ├── template.yaml                # SAM/CloudFormation template
│   └── deploy.sh                    # Deployment script
├── results/                         # Generated plots & metrics
└── models/                          # Trained model weights (gitignored)
```

## Dataset

[Dental OPG Xray Dataset](https://www.kaggle.com/datasets/imtkaggleteam/dental-opg-xray-dataset) (CC BY 4.0)

- 517 panoramic dental X-ray images across 6 classes
- Mapped to binary: Healthy Teeth → `acceptable`, all pathologies → `needs_review`
- Split: 361 train / 78 val / 78 test (stratified 70/15/15)

---

## What I'd Do With More Time

- **Larger dataset**: The current 517-image dataset is the primary bottleneck. A dataset with 5,000+ images would dramatically improve model performance and generalization.
- **Multi-class classification**: Classify specific defect types (caries, fractures, impacted teeth, infections) instead of binary.
- **3D dental data**: Incorporate CBCT scans or 3D mesh data for volumetric analysis.
- **A/B testing framework**: Compare model versions in production with gradual rollout.
- **SageMaker Pipelines**: Replace Lambda with SageMaker for training pipeline automation, model registry, and endpoint management.
- **CloudWatch monitoring**: Add inference latency metrics, error rate alarms, and model drift detection.
- **Grad-CAM visualizations**: Show which regions of the X-ray the model focuses on for each prediction.
- **ONNX export**: Convert models to ONNX for cross-platform deployment and faster inference.

---

## Dependencies

See [requirements.txt](requirements.txt) for the full list. Key frameworks:

- PyTorch 2.x + timm (primary model)
- TensorFlow 2.16 + Keras (baselines)
- scikit-learn (evaluation metrics)
- matplotlib + seaborn (visualization)
- boto3 (AWS deployment)
