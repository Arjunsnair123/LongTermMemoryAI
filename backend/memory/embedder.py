from typing import Any
import chromadb.utils.embedding_functions as embedding_functions


class MemoryEmbedder:
    """Provides vector embedding functions for ChromaDB."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._ef = embedding_functions.DefaultEmbeddingFunction()

    def get_embedding_function(self) -> Any:
        """Returns the underlying embedding function for ChromaDB collections."""
        return self._ef


# Global shared embedder instance
embedder = MemoryEmbedder()
