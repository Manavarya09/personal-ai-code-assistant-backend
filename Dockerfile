FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p ./chroma_db ./model_cache

# Set environment variables
ENV TRANSFORMERS_CACHE="./model_cache"
ENV HF_HOME="./model_cache"
ENV PORT=8000

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD gunicorn main:app --workers 4 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT
