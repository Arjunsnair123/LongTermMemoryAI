from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, status, BackgroundTasks
from pydantic import BaseModel, Field
from backend.llm.llama import llm_client
from backend.memory.memory_manager import memory_manager

router = APIRouter(prefix="/chat", tags=["chat"])

DEFAULT_SYSTEM_PROMPT = (
    "You are an intelligent, helpful AI assistant equipped with long-term memory. "
    "Maintain a friendly, concise, and helpful tone. "
    "When relevant past memories about the user are provided, naturally incorporate them into your responses."
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's prompt or message.")


class ChatResponse(BaseModel):
    response: str = Field(..., description="The assistant's generated response.")
    retrieved_memories: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="List of memories retrieved from ChromaDB that informed the response."
    )


class DirectMemoryRequest(BaseModel):
    content: str = Field(..., min_length=1, description="Fact or memory content to store.")
    category: Optional[str] = Field(default="fact", description="Memory category.")


@router.post("", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, background_tasks: BackgroundTasks):
    """
    Receives a user message, performs semantic memory retrieval from ChromaDB,
    generates an augmented response via Ollama, and schedules memory extraction.
    """
    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message cannot be empty."
        )

    try:
        # 1. Semantic retrieval of relevant past memories
        memory_context, retrieved_memories = memory_manager.retrieve_context(
            query=user_message,
            n_results=4
        )

        # 2. Construct system prompt with memory context
        system_prompt = DEFAULT_SYSTEM_PROMPT
        if memory_context:
            system_prompt = f"{DEFAULT_SYSTEM_PROMPT}\n\n{memory_context}"

        # 3. Call Ollama with user message
        messages = [
            {"role": "user", "content": user_message}
        ]
        assistant_reply = llm_client.chat(
            messages=messages,
            system_prompt=system_prompt
        )

        # 4. Extract and persist essential memories in background (non-blocking)
        background_tasks.add_task(
            memory_manager.process_and_store_interaction,
            user_message=user_message,
            assistant_reply=assistant_reply,
            metadata={"source": "chat"}
        )

        return ChatResponse(
            response=assistant_reply,
            retrieved_memories=retrieved_memories if retrieved_memories else None
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat error: {str(e)}"
        )


@router.get("/memories")
async def get_memories(limit: int = 50):
    """Lists stored memories from ChromaDB."""
    try:
        return memory_manager.list_all_memories(limit=limit)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch memories: {str(e)}"
        )


@router.post("/memories")
async def add_memory(req: DirectMemoryRequest):
    """Directly adds a memory item into ChromaDB."""
    try:
        mid = memory_manager.add_memory(
            content=req.content,
            metadata={"category": req.category, "source": "direct"}
        )
        return {"status": "created", "memory_id": mid}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create memory: {str(e)}"
        )


@router.delete("/memories")
async def clear_all_memories():
    """Clears all stored memories from ChromaDB."""
    try:
        memory_manager.clear_all()
        return {"status": "cleared", "message": "All memories deleted from ChromaDB."}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to clear memories: {str(e)}"
        )


@router.get("/stats")
async def get_memory_stats():
    """Returns memory statistics."""
    try:
        return memory_manager.get_stats()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get memory stats: {str(e)}"
        )
