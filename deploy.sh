#!/bin/bash

# AI Code Assistant - Backend Deployment Script
echo "🚀 Deploying AI Code Assistant Backend..."

# Navigate to the backend directory
cd "$(dirname "$0")"

# Check if we're in the right directory
if [ ! -f "requirements.txt" ] || [ ! -f "main.py" ]; then
    echo "❌ Error: Please run this script from the backend directory"
    exit 1
fi

# Setup virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
mkdir -p ./chroma_db
mkdir -p ./model_cache

# Set environment variables
export TRANSFORMERS_CACHE="./model_cache"
export HF_HOME="./model_cache"

# Production deployment using Gunicorn
echo "Installing Gunicorn for production deployment..."
pip install gunicorn

echo "Starting backend server in production mode..."
exec gunicorn main:app --workers 4 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

# Note: For actual production deployment, you might want to use
# a process manager like systemd, supervisor, or PM2
