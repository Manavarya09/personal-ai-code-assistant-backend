"""
AI Code Service
Handles AI-powered code completion and chat using LangChain and HuggingFace models.
"""

import os
import re
import logging
from typing import List, Dict, Any, Optional

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

from vector_store import VectorStoreService

logger = logging.getLogger(__name__)

class AICodeService:
    """AI service for code completion and assistance."""
    
    def __init__(self, vector_service: VectorStoreService):
        self.vector_service = vector_service
        self.llm = None
        self.chat_chain = None
        self.completion_chain = None
        
    async def initialize(self):
        """Initialize the AI service with language models."""
        try:
            logger.info("Initializing AI service...")
            
            # Use a lightweight model for better performance on local machines
            model_name = "microsoft/DialoGPT-medium"  # Good for chat
            code_model_name = "Salesforce/codet5-small"  # Good for code completion
            
            # Check if CUDA is available
            device = 0 if torch.cuda.is_available() else -1
            logger.info(f"Using device: {'GPU' if device == 0 else 'CPU'}")
            
            # Initialize chat model
            try:
                chat_pipeline = pipeline(
                    "text-generation",
                    model=model_name,
                    tokenizer=model_name,
                    max_length=512,
                    temperature=0.7,
                    do_sample=True,
                    device=device,
                    return_full_text=False
                )
                self.llm = HuggingFacePipeline(pipeline=chat_pipeline)
                logger.info(f"Chat model {model_name} loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load {model_name}, falling back to simple responses: {e}")
                self.llm = None
            
            # Initialize code completion model
            try:
                code_pipeline = pipeline(
                    "text2text-generation",
                    model=code_model_name,
                    tokenizer=code_model_name,
                    max_length=256,
                    temperature=0.3,
                    device=device
                )
                self.code_llm = HuggingFacePipeline(pipeline=code_pipeline)
                logger.info(f"Code model {code_model_name} loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load {code_model_name}, using fallback: {e}")
                self.code_llm = None
            
            # Setup chat chain
            self._setup_chat_chain()
            
            # Setup completion chain
            self._setup_completion_chain()
            
            logger.info("AI service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize AI service: {e}")
            # Initialize with fallback responses
            self.llm = None
            self.code_llm = None
    
    def _setup_chat_chain(self):
        """Setup the chat conversation chain."""
        if not self.llm:
            return
            
        chat_template = ChatPromptTemplate.from_template("""
You are an AI coding assistant helping developers with Python code. You are knowledgeable, helpful, and provide clear explanations.

Project Context:
{context}

Chat History:
{history}

User Question: {question}

Provide a helpful response. If you're providing code, format it clearly. Be concise but thorough.
""")
        
        self.chat_chain = chat_template | self.llm | StrOutputParser()
    
    def _setup_completion_chain(self):
        """Setup the code completion chain."""
        if not self.code_llm:
            return
            
        completion_template = PromptTemplate.from_template("""
Complete the following Python code:

{code_context}

Current line: {current_line}
Cursor position: Line {line}, Column {column}

Complete the code naturally. Provide only the completion, not the entire code.
""")
        
        self.completion_chain = completion_template | self.code_llm | StrOutputParser()
    
    async def generate_chat_response(
        self, 
        message: str, 
        context: List[str], 
        history: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate a chat response with project context."""
        try:
            # Get relevant context from vector store
            relevant_context = await self.vector_service.search_relevant_context(message)
            
            # Combine project context
            all_context = "\n".join(context + relevant_context)
            
            # Format chat history
            history_text = "\n".join([
                f"{msg['type']}: {msg['content']}"
                for msg in history[-5:]  # Last 5 messages
            ])
            
            if self.chat_chain:
                # Use LLM for response
                response = await self.chat_chain.ainvoke({
                    "context": all_context[:2000],  # Limit context size
                    "history": history_text,
                    "question": message
                })
                
                # Extract code if present
                code_match = re.search(r'```(?:python)?\n([^`]+)```', response)
                code = code_match.group(1).strip() if code_match else None
                
                # Clean response text
                clean_response = re.sub(r'```(?:python)?\n[^`]+```', '[Code block above]', response)
                
                return {
                    "message": clean_response.strip(),
                    "code": code
                }
            else:
                # Fallback responses
                return await self._generate_fallback_chat_response(message, context)
                
        except Exception as e:
            logger.error(f"Error generating chat response: {e}")
            return {
                "message": "I encountered an error while processing your request. Could you please try rephrasing your question?",
                "code": None
            }
    
    async def generate_code_completion(
        self,
        content: str,
        position: Dict[str, int],
        context: List[Any]
    ) -> str:
        """Generate code completion suggestions."""
        try:
            line_num = position.get("line", 1)
            column = position.get("column", 1)
            
            lines = content.split('\n')
            if line_num > len(lines):
                current_line = ""
            else:
                current_line = lines[line_num - 1][:column - 1] if line_num > 0 else ""
            
            # Get surrounding context (5 lines before and after)
            start_line = max(0, line_num - 6)
            end_line = min(len(lines), line_num + 5)
            code_context = "\n".join(lines[start_line:end_line])
            
            if self.completion_chain:
                # Use LLM for completion
                suggestion = await self.completion_chain.ainvoke({
                    "code_context": code_context,
                    "current_line": current_line,
                    "line": line_num,
                    "column": column
                })
                
                # Clean and format suggestion
                suggestion = suggestion.strip()
                if suggestion and len(suggestion) < 200:  # Reasonable completion length
                    return suggestion
            
            # Fallback completions
            return self._generate_fallback_completion(current_line, content)
            
        except Exception as e:
            logger.error(f"Error generating code completion: {e}")
            return ""
    
    async def _generate_fallback_chat_response(self, message: str, context: List[str]) -> Dict[str, Any]:
        """Generate fallback responses when LLM is not available."""
        message_lower = message.lower()
        
        if "error" in message_lower or "bug" in message_lower:
            return {
                "message": "I'd be happy to help you debug! Can you share the error message and the relevant code? Common debugging steps include:\n\n1. Check for syntax errors\n2. Verify variable names and scoping\n3. Add print statements to trace execution\n4. Check data types and values",
                "code": None
            }
        elif "function" in message_lower or "def" in message_lower:
            return {
                "message": "I can help you create a function! Here's a basic template:",
                "code": "def function_name(parameter1, parameter2):\n    \"\"\"Description of what the function does.\"\"\"\n    # Your code here\n    return result"
            }
        elif "class" in message_lower:
            return {
                "message": "Here's a basic class template:",
                "code": "class ClassName:\n    def __init__(self, parameter):\n        self.parameter = parameter\n    \n    def method_name(self):\n        # Your method code here\n        pass"
            }
        elif "import" in message_lower or "module" in message_lower:
            return {
                "message": "Here are some common Python import patterns:\n\n• `import module_name`\n• `from module import function`\n• `import module as alias`\n• `from module import *` (use sparingly)\n\nWhat specific module are you trying to import?",
                "code": None
            }
        else:
            return {
                "message": "I'm here to help with your Python code! You can ask me about:\n\n• Writing functions and classes\n• Debugging errors\n• Code examples\n• Best practices\n• Specific programming concepts\n\nWhat would you like to work on?",
                "code": None
            }
    
    def _generate_fallback_completion(self, current_line: str, full_content: str) -> str:
        """Generate simple fallback completions."""
        line_stripped = current_line.strip()
        
        # Common Python completions
        if line_stripped.endswith("if "):
            return "condition:"
        elif line_stripped.endswith("for "):
            return "item in items:"
        elif line_stripped.endswith("while "):
            return "condition:"
        elif line_stripped.endswith("def "):
            return "function_name():"
        elif line_stripped.endswith("class "):
            return "ClassName:"
        elif line_stripped.endswith("try:"):
            return "\n    pass\nexcept Exception as e:\n    pass"
        elif line_stripped.endswith("import "):
            return "os"
        elif line_stripped.endswith("from "):
            return "module import function"
        elif line_stripped.endswith("print("):
            return "\"Hello, World!\")"
        elif "def " in line_stripped and line_stripped.endswith(":"):
            return "\n    \"\"\"Function description.\"\"\"\n    pass"
        
        return ""
