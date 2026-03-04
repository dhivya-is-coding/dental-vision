FROM public.ecr.aws/lambda/python:3.10

# Install PyTorch CPU-only (smaller image) and dependencies
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
    torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
    Pillow boto3

# Copy handler code
COPY lambda_handler.py ${LAMBDA_TASK_ROOT}/

CMD ["lambda_handler.lambda_handler"]
