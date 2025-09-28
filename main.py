"""
AI Code Assistant Backend
FastAPI server with LangChain integration for code completion and chat.
"""

import os
import logging
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ai_service import AICodeService
from vector_store import VectorStoreService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global services
ai_service: Optional[AICodeService] = None
vector_service: Optional[VectorStoreService] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup and cleanup on shutdown."""
    global ai_service, vector_service
    
    logger.info("Starting AI Code Assistant Backend...")
    
    try:
        # Initialize vector store
        vector_service = VectorStoreService()
        await vector_service.initialize()
        logger.info("Vector store initialized")
        
        # Initialize AI service
        ai_service = AICodeService(vector_service)
        await ai_service.initialize()
        logger.info("AI service initialized")
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise
    
    yield
    
    # Cleanup
    if vector_service:
        await vector_service.cleanup()
    logger.info("Services cleaned up")

# FastAPI app
app = FastAPI(
    title="AI Code Assistant API",
    description="Backend API for AI-powered code completion and assistance",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatMessage(BaseModel):
    id: str
    type: str  # "user" or "assistant"
    content: str
    timestamp: str

class ChatRequest(BaseModel):
    message: str
    context: List[str] = Field(default_factory=list, description="Project context files")
    history: List[ChatMessage] = Field(default_factory=list, description="Chat history")

class ChatResponse(BaseModel):
    message: str
    code: Optional[str] = None

class CompletionRequest(BaseModel):
    content: str
    position: Dict[str, int]  # line and column
    context: List[Dict[str, str]] = Field(default_factory=list)

class CompletionResponse(BaseModel):
    suggestion: str

class FileContext(BaseModel):
    name: str
    content: str

class ProjectContext(BaseModel):
    files: List[FileContext]

# Health check
@app.get("/health", status_code=200)
async def health_check():
    """Health check endpoint for monitoring and container health checks."""
    return {"status": "healthy", "services": {
        "ai_service": "initialized" if ai_service else "not_initialized",
        "vector_service": "initialized" if vector_service else "not_initialized"
    }}

# Chat endpoint
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat requests with AI assistance."""
    if not ai_service:
        raise HTTPException(status_code=503, detail="AI service not available")
    
    try:
        logger.info(f"Processing chat request: {request.message[:50]}...")
        
        response = await ai_service.generate_chat_response(
            message=request.message,
            context=request.context,
            history=[msg.dict() for msg in request.history]
        )
        
        return ChatResponse(
            message=response.get("message", ""),
            code=response.get("code")
        )
    
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Code completion endpoint
@app.post("/api/completion", response_model=CompletionResponse)
async def complete_code(request: CompletionRequest):
    """Handle code completion requests."""
    if not ai_service:
        raise HTTPException(status_code=503, detail="AI service not available")
    
    try:
        logger.info(f"Processing completion request at line {request.position.get('line', 0)}")
        
        suggestion = await ai_service.generate_code_completion(
            content=request.content,
            position=request.position,
            context=[FileContext(**ctx) for ctx in request.context]
        )
        
        return CompletionResponse(suggestion=suggestion)
    
    except Exception as e:
        logger.error(f"Completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Project context endpoint
@app.post("/api/context")
async def update_project_context(request: ProjectContext):
    """Update the project context in the vector store."""
    if not vector_service:
        raise HTTPException(status_code=503, detail="Vector service not available")
    
    try:
        logger.info(f"Updating project context with {len(request.files)} files")
        
        await vector_service.update_project_context([
            {"name": file.name, "content": file.content}
            for file in request.files
        ])
        
        return {"status": "success", "message": "Project context updated"}
    
    except Exception as e:
        logger.error(f"Context update error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "AI Code Assistant API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "chat": "/api/chat",
            "completion": "/api/completion",
            "context": "/api/context"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )