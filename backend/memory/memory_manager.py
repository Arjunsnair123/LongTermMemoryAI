from typing import List, Dict, Any, Tuple, Optional
from backend.memory.store import memory_store, ChromaMemoryStore
from backend.memory.extractor import memory_extractor, MemoryExtractor
from backend.memory.retriever import memory_retriever, MemoryRetriever


class MemoryManager:
    """
    Central coordinator for the long-term memory system.
    Orchestrates semantic retrieval, memory extraction, and persistent storage.
    """

    def __init__(
        self,
        store: Optional[ChromaMemoryStore] = None,
        extractor: Optional[MemoryExtractor] = None,
        retriever: Optional[MemoryRetriever] = None,
    ):
        self.store = store or memory_store
        self.extractor = extractor or memory_extractor
        self.retriever = retriever or memory_retriever

    def retrieve_context(
        self,
        query: str,
        n_results: int = 4,
        distance_threshold: float = 1.3,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Retrieves top relevant memories for a user query and formats them into a context prompt.
        """
        return self.retriever.get_context(
            query=query,
            n_results=n_results,
            distance_threshold=distance_threshold
        )

    def process_and_store_interaction(
        self,
        user_message: str,
        assistant_reply: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """
        Extracts essential facts from a conversation turn and persists them into ChromaDB.
        Returns the list of newly created memory IDs.
        """
        extracted_facts = self.extractor.extract_memories(
            user_message=user_message,
            assistant_reply=assistant_reply
        )

        memory_ids: List[str] = []
        for fact in extracted_facts:
            # Avoid duplicate or near-identical storage if already existing
            existing = self.store.query_memories(query_text=fact, n_results=1)
            if existing and existing[0].get("distance", 1.0) < 0.2:
                # Highly similar memory already exists, update access instead of duplicate insert
                continue

            mid = self.store.add_memory(
                content=fact,
                metadata=metadata or {"category": "user_fact"}
            )
            memory_ids.append(mid)

        return memory_ids

    def add_memory(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Directly writes a memory entry."""
        return self.store.add_memory(content=content, metadata=metadata)

    def list_all_memories(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Lists all stored memories."""
        return self.store.list_memories(limit=limit)

    def delete_memory(self, memory_id: str) -> None:
        """Deletes a memory by ID."""
        self.store.delete_memory(memory_id)

    def clear_all(self) -> None:
        """Clears all stored memories."""
        self.store.clear_all()

    def get_stats(self) -> Dict[str, Any]:
        """Returns statistics about stored memories."""
        count = self.store.count()
        return {
            "total_memories": count,
            "storage_path": self.store.persist_dir,
            "collection_name": self.store.collection_name,
        }


# Global shared manager instance
memory_manager = MemoryManager()
