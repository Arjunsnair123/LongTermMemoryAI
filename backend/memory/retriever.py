from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple, Optional
from backend.memory.store import memory_store


class MemoryRetriever:
    """Retrieves semantically relevant memories from ChromaDB and formats them for prompt injection."""

    def __init__(self, store=None):
        self.store = store or memory_store

    def retrieve(
        self,
        query: str,
        n_results: int = 4,
        distance_threshold: Optional[float] = 0.85,
        update_access: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves top relevant memories for a query, optionally filtering by distance threshold.
        Also updates the access metadata (access_count, last_accessed_at).
        """
        if not query or not query.strip():
            return []

        results = self.store.query_memories(query_text=query, n_results=n_results)

        relevant_memories: List[Dict[str, Any]] = []
        for mem in results:
            dist = mem.get("distance", 0.0)
            if distance_threshold is not None and dist is not None and dist > distance_threshold:
                continue

            relevant_memories.append(mem)

            if update_access:
                try:
                    meta = mem.get("metadata", {})
                    current_count = int(meta.get("access_count", 0)) + 1
                    updated_meta = {
                        **meta,
                        "access_count": current_count,
                        "last_accessed_at": datetime.now(timezone.utc).isoformat(),
                    }
                    self.store.update_memory(memory_id=mem["id"], metadata=updated_meta)
                except Exception as e:
                    print(f"[MemoryRetriever] Warning updating access metadata for {mem['id']}: {e}")

        return relevant_memories

    def format_for_system_prompt(self, memories: List[Dict[str, Any]]) -> str:
        """
        Formats a list of memory dicts into a clean context block for the LLM system prompt.
        """
        if not memories:
            return ""

        lines = [
            "### Relevant Past Memories & User Context:",
            "Use the following retrieved memories to personalize and inform your response if applicable:"
        ]
        for idx, mem in enumerate(memories, 1):
            content = mem.get("content", "").strip()
            if content:
                lines.append(f"- {content}")

        lines.append("---")
        return "\n".join(lines)

    def get_context(
        self,
        query: str,
        n_results: int = 4,
        distance_threshold: Optional[float] = 0.85,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Convenience method that retrieves memories and returns both the formatted prompt string
        and the raw list of memory items.
        """
        memories = self.retrieve(
            query=query,
            n_results=n_results,
            distance_threshold=distance_threshold,
            update_access=True
        )
        context_str = self.format_for_system_prompt(memories)
        return context_str, memories


# Global shared retriever instance
memory_retriever = MemoryRetriever()
