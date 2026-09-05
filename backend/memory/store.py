import os
import uuid
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import chromadb
from backend.memory.embedder import embedder


class ChromaMemoryStore:
    """Persistent ChromaDB storage for long-term agent memories."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: str = "agent_memories",
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.persist_dir = persist_dir or os.getenv(
            "CHROMA_PERSIST_DIR",
            os.path.join(base_dir, "data", "chroma")
        )
        os.makedirs(self.persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=embedder.get_embedding_function(),
            metadata={"hnsw:space": "cosine", "description": "Long-term conversation memories"}
        )

    def add_memory(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        memory_id: Optional[str] = None,
    ) -> str:
        """
        Adds a single memory item to ChromaDB.
        """
        if not content or not content.strip():
            raise ValueError("Memory content cannot be empty.")

        mid = memory_id or str(uuid.uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()

        meta = {
            "created_at": now_iso,
            "last_accessed_at": now_iso,
            "access_count": 0,
            "category": "fact",
            "decay_score": 1.0,
        }
        if metadata:
            meta.update(metadata)

        self.collection.add(
            ids=[mid],
            documents=[content.strip()],
            metadatas=[meta],
        )
        return mid

    def query_memories(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Searches semantically for memories relevant to the query string.
        """
        if not query_text or not query_text.strip():
            return []

        total_count = self.collection.count()
        if total_count == 0:
            return []

        fetch_k = min(n_results, total_count)
        kwargs: Dict[str, Any] = {
            "query_texts": [query_text.strip()],
            "n_results": fetch_k,
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        memories: List[Dict[str, Any]] = []
        if not results or not results["ids"] or not results["ids"][0]:
            return memories

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ids)
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)

        for mid, doc, meta, dist in zip(ids, documents, metadatas, distances):
            memories.append({
                "id": mid,
                "content": doc,
                "metadata": meta,
                "distance": dist,
            })

        return memories

    def get_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single memory by ID."""
        res = self.collection.get(ids=[memory_id])
        if not res or not res["ids"]:
            return None
        return {
            "id": res["ids"][0],
            "content": res["documents"][0],
            "metadata": res["metadatas"][0] if res.get("metadatas") else {},
        }

    def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Updates content and/or metadata of an existing memory."""
        update_args: Dict[str, Any] = {"ids": [memory_id]}
        if content is not None:
            update_args["documents"] = [content]
        if metadata is not None:
            update_args["metadatas"] = [metadata]

        self.collection.update(**update_args)

    def delete_memory(self, memory_id: str) -> None:
        """Deletes a memory item by ID."""
        self.collection.delete(ids=[memory_id])

    def list_memories(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Lists stored memories up to the specified limit."""
        res = self.collection.get(limit=limit)
        memories: List[Dict[str, Any]] = []
        if not res or not res["ids"]:
            return memories

        for mid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"] or [{}] * len(res["ids"])):
            memories.append({
                "id": mid,
                "content": doc,
                "metadata": meta,
            })
        return memories

    def count(self) -> int:
        """Returns the total number of memories stored."""
        return self.collection.count()

    def clear_all(self) -> None:
        """Clears all memories from the collection."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=embedder.get_embedding_function(),
            metadata={"hnsw:space": "cosine", "description": "Long-term conversation memories"}
        )


# Global shared store instance
memory_store = ChromaMemoryStore()
