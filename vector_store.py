"""
Vector Store Service
Manages project context using ChromaDB for semantic search and retrieval.
"""

import logging
import hashlib
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

class VectorStoreService:
    """Vector store service for managing project context."""
    
    def __init__(self):
        self.client = None
        self.collection = None
        
    async def initialize(self):
        """Initialize ChromaDB client and collection."""
        try:
            logger.info("Initializing vector store...")
            
            # Initialize ChromaDB client with persistent storage
            self.client = chromadb.PersistentClient(
                path="./chroma_db",
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name="code_context",
                metadata={"description": "AI Code Assistant project context"}
            )
            
            logger.info("Vector store initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise
    
    async def cleanup(self):
        """Cleanup vector store resources."""
        try:
            if self.client:
                # Optional: Clear collection if needed
                pass
            logger.info("Vector store cleaned up")
        except Exception as e:
            logger.warning(f"Error during vector store cleanup: {e}")
    
    async def update_project_context(self, files: List[Dict[str, str]]):
        """Update project context with new files."""
        if not self.collection:
            logger.warning("Vector store not initialized")
            return
            
        try:
            logger.info(f"Updating project context with {len(files)} files")
            
            # Clear existing context
            self.collection.delete(where={})
            
            documents = []
            metadatas = []
            ids = []
            
            for file_info in files:
                filename = file_info.get("name", "")
                content = file_info.get("content", "")
                
                if not content.strip():
                    continue
                
                # Create chunks from file content
                chunks = self._chunk_code(content, filename)
                
                for i, chunk in enumerate(chunks):
                    doc_id = hashlib.md5(f"{filename}_{i}_{chunk[:100]}".encode()).hexdigest()
                    
                    documents.append(chunk)
                    metadatas.append({
                        "filename": filename,
                        "chunk_index": i,
                        "file_type": filename.split(".")[-1] if "." in filename else "unknown"
                    })
                    ids.append(doc_id)
            
            if documents:
                # Add documents to collection
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids
                )
                
                logger.info(f"Added {len(documents)} code chunks to vector store")
            else:
                logger.warning("No valid documents to add to vector store")
                
        except Exception as e:
            logger.error(f"Error updating project context: {e}")
            raise
    
    async def search_relevant_context(self, query: str, n_results: int = 5) -> List[str]:
        """Search for relevant context based on query."""
        if not self.collection:
            logger.warning("Vector store not initialized")
            return []
            
        try:
            # Search for relevant documents
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["documents", "metadatas"]
            )
            
            if not results["documents"] or not results["documents"][0]:
                return []
            
            # Format results with context
            context_items = []
            for doc, metadata in zip(results["documents"][0], results["metadatas"][0]):
                filename = metadata.get("filename", "unknown")
                context_items.append(f"# From {filename}:\\n{doc}")
            
            return context_items
            
        except Exception as e:
            logger.error(f"Error searching relevant context: {e}")
            return []
    
    def _chunk_code(self, content: str, filename: str, max_chunk_size: int = 500) -> List[str]:
        """Split code content into meaningful chunks."""
        lines = content.split('\\n')
        chunks = []
        current_chunk = []
        current_size = 0
        
        # For Python files, try to keep functions/classes together
        if filename.endswith('.py'):
            i = 0
            while i < len(lines):
                line = lines[i]
                
                # Check if this is a function or class definition
                if (line.strip().startswith('def ') or 
                    line.strip().startswith('class ') or
                    line.strip().startswith('async def ')):
                    
                    # Save current chunk if it exists
                    if current_chunk:
                        chunks.append('\\n'.join(current_chunk))
                        current_chunk = []
                        current_size = 0
                    
                    # Collect the entire function/class
                    function_lines = [line]
                    indent_level = len(line) - len(line.lstrip())
                    i += 1
                    
                    # Collect all lines belonging to this function/class
                    while i < len(lines):
                        next_line = lines[i]
                        
                        # Empty lines are part of the function
                        if not next_line.strip():
                            function_lines.append(next_line)
                            i += 1
                            continue
                        
                        # Lines with greater indentation are part of the function
                        next_indent = len(next_line) - len(next_line.lstrip())
                        if next_indent > indent_level:
                            function_lines.append(next_line)
                            i += 1
                            continue
                        
                        # If we hit a line at the same or less indentation, function is done
                        break
                    
                    # Add function as a chunk
                    function_text = '\\n'.join(function_lines)
                    if len(function_text) > max_chunk_size:
                        # If function is too large, split it
                        chunks.extend(self._split_large_chunk(function_text, max_chunk_size))
                    else:
                        chunks.append(function_text)
                    
                else:
                    # Regular line processing
                    if current_size + len(line) > max_chunk_size and current_chunk:
                        chunks.append('\\n'.join(current_chunk))
                        current_chunk = []
                        current_size = 0
                    
                    current_chunk.append(line)
                    current_size += len(line)
                    i += 1
        
        else:
            # Simple chunking for non-Python files
            for line in lines:
                if current_size + len(line) > max_chunk_size and current_chunk:
                    chunks.append('\\n'.join(current_chunk))
                    current_chunk = []
                    current_size = 0
                
                current_chunk.append(line)
                current_size += len(line)
        
        # Add remaining chunk
        if current_chunk:
            chunks.append('\\n'.join(current_chunk))
        
        return [chunk for chunk in chunks if chunk.strip()]
    
    def _split_large_chunk(self, chunk: str, max_size: int) -> List[str]:
        """Split large chunks into smaller pieces."""
        lines = chunk.split('\\n')
        chunks = []
        current_chunk = []
        current_size = 0
        
        for line in lines:
            if current_size + len(line) > max_size and current_chunk:
                chunks.append('\\n'.join(current_chunk))
                current_chunk = []
                current_size = 0
            
            current_chunk.append(line)
            current_size += len(line)
        
        if current_chunk:
            chunks.append('\\n'.join(current_chunk))
        
        return chunks