import json
import os
from typing import List, Dict, Any

from backend.memory.memory_manager import memory_manager


class MemoryRetrievalEvaluator:
    """
    Evaluates semantic memory retrieval.

    The evaluation dataset contains:
        - a query
        - one or more relevant memory texts

    The evaluator runs the real retrieval system and checks
    whether the expected memories appear in the retrieved results.
    """

    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path

        with open(dataset_path, "r", encoding="utf-8") as f:
            self.dataset = json.load(f)

    @staticmethod
    def normalize(text: str) -> str:
        """
        Normalizes text for exact ground-truth comparison.
        """
        return " ".join(text.lower().strip().split())

    def is_relevant(
        self,
        retrieved_memory: Dict[str, Any],
        relevant_texts: List[str]
    ) -> bool:
        """
        Determines whether a retrieved memory matches one of
        the expected ground-truth memories.
        """

        retrieved_text = self.normalize(
            retrieved_memory.get("content", "")
        )

        normalized_targets = [
            self.normalize(text)
            for text in relevant_texts
        ]

        return retrieved_text in normalized_targets

    def evaluate_query(
        self,
        query_item: Dict[str, Any],
        k: int = 5
    ) -> Dict[str, Any]:

        query = query_item["query"]
        relevant_texts = query_item["relevant_memory_text"]

        # Run the REAL memory retrieval system
        retrieved = memory_manager.retriever.retrieve(
            query=query,
            n_results=k,
            distance_threshold=None,
            update_access=False
        )

        retrieved_results = []

        for rank, memory in enumerate(retrieved, start=1):

            relevant = self.is_relevant(
                memory,
                relevant_texts
            )

            retrieved_results.append({
                "rank": rank,
                "memory_id": memory.get("id"),
                "content": memory.get("content"),
                "distance": memory.get("distance"),
                "relevant": relevant
            })

        # Find rank of first relevant memory
        relevant_ranks = [
            item["rank"]
            for item in retrieved_results
            if item["relevant"]
        ]

        first_relevant_rank = (
            min(relevant_ranks)
            if relevant_ranks
            else None
        )

        # Hit@K
        hit_at_k = 1 if first_relevant_rank is not None else 0

        # Reciprocal Rank
        reciprocal_rank = (
            1.0 / first_relevant_rank
            if first_relevant_rank
            else 0.0
        )

        # Precision@K
        relevant_count = sum(
            1
            for item in retrieved_results
            if item["relevant"]
        )

        precision_at_k = (
            relevant_count / len(retrieved_results)
            if retrieved_results
            else 0.0
        )

        return {
            "id": query_item["id"],
            "query": query,
            "expected_memories": relevant_texts,
            "retrieved": retrieved_results,
            "first_relevant_rank": first_relevant_rank,
            "hit_at_k": hit_at_k,
            "reciprocal_rank": reciprocal_rank,
            "precision_at_k": precision_at_k
        }

    def evaluate(self, k: int = 5) -> Dict[str, Any]:

        results = []

        for query_item in self.dataset:
            result = self.evaluate_query(
                query_item,
                k=k
            )

            results.append(result)

        total = len(results)

        if total == 0:
            return {
                "num_queries": 0,
                "results": []
            }

        hit_rate = (
            sum(r["hit_at_k"] for r in results) / total
        )

        mrr = (
            sum(r["reciprocal_rank"] for r in results) / total
        )

        precision = (
            sum(r["precision_at_k"] for r in results) / total
        )

        return {
            "num_queries": total,
            "k": k,
            "hit_rate_at_k": hit_rate,
            "mrr": mrr,
            "precision_at_k": precision,
            "results": results
        }


def save_results(
    results: Dict[str, Any],
    output_path: str
):

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )