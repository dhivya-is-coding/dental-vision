#!/bin/bash
# DentalVision - AWS Deployment Script
# Prerequisites: AWS CLI, AWS SAM CLI, Docker
#
# This script builds and deploys the dental classifier as a serverless API.

set -e

STACK_NAME="dental-vision"
REGION="us-east-1"
ECR_REPO="dental-vision"

echo "=== DentalVision Deployment ==="

# 1. Upload model to S3
echo "Step 1: Getting model bucket name..."
BUCKET=$(aws cloudformation describe-stacks \
  --stack-name $STACK_NAME \
  --query "Stacks[0].Outputs[?OutputKey=='ModelBucketName'].OutputValue" \
  --output text 2>/dev/null || echo "")

if [ -z "$BUCKET" ]; then
    echo "Stack not yet deployed. Will deploy first, then upload model."
else
    echo "Uploading model to s3://$BUCKET/pytorch_resnet50_traced.pt"
    aws s3 cp models/pytorch_resnet50_traced.pt "s3://$BUCKET/pytorch_resnet50_traced.pt"
fi

# 2. Build the Docker image
echo "Step 2: Building SAM application..."
cd infrastructure
sam build

# 3. Deploy
echo "Step 3: Deploying to AWS..."
sam deploy \
  --stack-name $STACK_NAME \
  --region $REGION \
  --resolve-image-repos \
  --capabilities CAPABILITY_IAM \
  --no-confirm-changeset

# 4. Upload model if first deploy
if [ -z "$BUCKET" ]; then
    BUCKET=$(aws cloudformation describe-stacks \
      --stack-name $STACK_NAME \
      --query "Stacks[0].Outputs[?OutputKey=='ModelBucketName'].OutputValue" \
      --output text)
    echo "Uploading model to s3://$BUCKET/pytorch_resnet50_traced.pt"
    cd ..
    aws s3 cp models/pytorch_resnet50_traced.pt "s3://$BUCKET/pytorch_resnet50_traced.pt"
fi

# 5. Get API URL
API_URL=$(aws cloudformation describe-stacks \
  --stack-name $STACK_NAME \
  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" \
  --output text)

echo ""
echo "=== Deployment Complete ==="
echo "API URL: $API_URL"
echo ""
echo "Test with:"
echo "  IMAGE_B64=\$(base64 -i data/test/acceptable/some_image.jpg)"
echo "  curl -X POST $API_URL -H 'Content-Type: application/json' -d \"{\\\"image\\\": \\\"\$IMAGE_B64\\\"}\""
