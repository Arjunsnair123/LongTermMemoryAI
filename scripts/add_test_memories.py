import os
import sys

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)

from backend.memory.memory_manager import memory_manager


test_memories = [
    "User prefers Python for AI projects.",
    "User has a pet dog named Max.",
    "User is studying neural networks.",
    "User is allergic to peanuts.",
    "User enjoys dark mode interfaces.",
    "User is working on a long-term memory system for AI.",
    "User uses ChromaDB for vector storage.",
    "User uses Llama as the language model.",
    "User is interested in retrieval augmented generation.",
    "User prefers concise explanations for technical topics."
]


def main():

    print("=" * 60)
    print("ADDING TEST MEMORIES")
    print("=" * 60)

    for memory in test_memories:

        memory_id = memory_manager.add_memory(
            content=memory,
            metadata={
                "category": "evaluation_test"
            }
        )

        print(f"\nMemory added:")
        print(f"  ID: {memory_id}")
        print(f"  Content: {memory}")

    print("\n" + "=" * 60)
    print("TEST MEMORIES ADDED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()