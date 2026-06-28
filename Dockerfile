# Use lightweight Python base image
FROM python:3.11-slim

# Prevent interactive prompts during installation
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies required for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
# Using CPU-only PyTorch version to keep container size small (sub-1.5GB instead of 5GB+)
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY model.pth .
COPY templates/ ./templates/
COPY static/ ./static/

# Pre-download MTCNN model weights during build to prevent cold-start delays
RUN python -c "from facenet_pytorch import MTCNN; MTCNN(device='cpu')"

# Expose port (Cloud Run sets PORT env variable automatically)
EXPOSE 8080

# Run using Gunicorn (production WSGI server)
CMD gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 4 --timeout 0 app:app
