import os
import sys
import json

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)

from evaluation.evaluator import (
    MemoryRetrievalEvaluator,
    save_results
)


def print_query_result(result):

    print("\n" + "=" * 70)

    print(f"Query ID: {result['id']}")
    print(f"Query: {result['query']}")

    print("\nExpected memory:")
    for memory in result["expected_memories"]:
        print(f"  ✓ {memory}")

    print("\nRetrieved memories:")

    for item in result["retrieved"]:

        mark = "✓" if item["relevant"] else " "

        print(
            f"  {mark} "
            f"Rank {item['rank']} | "
            f"Distance: {item['distance']:.4f} | "
            f"{item['content']}"
        )

    print(
        f"\nFirst relevant rank: "
        f"{result['first_relevant_rank']}"
    )

    print(
        f"Hit@K: "
        f"{result['hit_at_k']}"
    )

    print(
        f"Reciprocal Rank: "
        f"{result['reciprocal_rank']:.4f}"
    )

    print(
        f"Precision@K: "
        f"{result['precision_at_k']:.4f}"
    )


def main():

    dataset_path = os.path.join(
        PROJECT_ROOT,
        "evaluation",
        "dataset.json"
    )

    output_path = os.path.join(
        PROJECT_ROOT,
        "evaluation",
        "results",
        "retrieval_results.json"
    )

    evaluator = MemoryRetrievalEvaluator(
        dataset_path
    )

    # Evaluate Top-5 retrieval
    results = evaluator.evaluate(k=5)

    print("\n")
    print("=" * 70)
    print("LONG-TERM MEMORY RETRIEVAL EVALUATION")
    print("=" * 70)

    print(
        f"\nNumber of queries: "
        f"{results['num_queries']}"
    )

    print(
        f"Hit@5: "
        f"{results['hit_rate_at_k']:.4f}"
    )

    print(
        f"MRR: "
        f"{results['mrr']:.4f}"
    )

    print(
        f"Precision@5: "
        f"{results['precision_at_k']:.4f}"
    )

    for result in results["results"]:
        print_query_result(result)

    save_results(
        results,
        output_path
    )

    print("\n")
    print(f"Results saved to:")
    print(output_path)


if __name__ == "__main__":
    main()