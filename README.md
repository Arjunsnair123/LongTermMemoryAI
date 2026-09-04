# Long-Term Memory AI

## Project Title

Usage-Aware Adaptive Forgetting: A Lifecycle Framework for AI Agent Memory

## Description

This project develops a single AI agent with an external long-term
memory system. The system stores conversational memories using
vector representations and retrieves relevant memories during
future conversations.

The research component focuses on usage-aware adaptive forgetting,
where memory usage influences the lifecycle of individual memories.

## Architecture

User
↓
HTML/CSS/JavaScript
↓
FastAPI
↓
Llama
↓
Memory Extraction
↓
Embedding Model
↓
ChromaDB
↓
Semantic Retrieval
↓
Llama

Research lifecycle:

Memory Usage
↓
Memory Score
↓
Adaptive Decay
↓
Threshold-based Pruning

## Project Structure

- `frontend/` - Web-based chatbot interface
- `backend/` - FastAPI backend
- `backend/llm/` - Llama/Ollama integration
- `backend/memory/` - Long-term memory system
- `data/` - Local data and vector database
- `evaluation/` - LOCOMO and baseline evaluation
- `tests/` - Automated tests
- `scripts/` - Utility scripts

## Development Status

### Current

- Project structure
- FastAPI foundation
- Git/GitHub collaboration

### Planned

- Chatbot frontend
- Llama integration
- Memory extraction
- Vector storage
- Semantic retrieval
- Usage tracking
- Adaptive memory decay
- Memory pruning
- LOCOMO evaluation