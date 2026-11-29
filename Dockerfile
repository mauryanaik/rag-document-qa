FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch build first
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy application source code
COPY src/ /app/src/

# Set runtime environment variables
ENV STORAGE_DIR=/app/storage \
    HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/app/src

EXPOSE 8000 8501

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
