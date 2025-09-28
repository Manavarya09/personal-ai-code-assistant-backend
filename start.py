#!/usr/bin/env python3
"""
Startup script for AI Code Assistant Backend
"""

import os
import sys
import subprocess
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if all required dependencies are installed."""
    try:
        import fastapi
        import uvicorn
        import langchain
        import langchain_community
        import langchain_huggingface
        import chromadb
        import transformers
        import torch
        logger.info("All dependencies are installed")
        return True
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.info("Please run: pip install -r requirements.txt")
        return False

def main():
    """Main startup function."""
    logger.info("Starting AI Code Assistant Backend...")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Set environment variables
    os.environ.setdefault("TRANSFORMERS_CACHE", "./model_cache")
    os.environ.setdefault("HF_HOME", "./model_cache")
    
    # Create necessary directories
    os.makedirs("./chroma_db", exist_ok=True)
    os.makedirs("./model_cache", exist_ok=True)
    
    try:
        # Start the server
        logger.info("Starting FastAPI server on http://localhost:8000")
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "main:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload",
            "--log-level", "info"
        ])
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()