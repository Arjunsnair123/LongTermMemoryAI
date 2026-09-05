import unittest
import os
import shutil
import tempfile
from backend.memory.store import ChromaMemoryStore
from backend.memory.retriever import MemoryRetriever
from backend.memory.extractor import MemoryExtractor
from backend.memory.memory_manager import MemoryManager
from fastapi.testclient import TestClient
from backend.main import app


class TestMemoryModule(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.store = ChromaMemoryStore(
            persist_dir=self.test_dir,
            collection_name="test_memories"
        )
        self.retriever = MemoryRetriever(store=self.store)
        self.extractor = MemoryExtractor()
        self.manager = MemoryManager(
            store=self.store,
            extractor=self.extractor,
            retriever=self.retriever
        )

    def tearDown(self):
        try:
            shutil.rmtree(self.test_dir)
        except Exception:
            pass

    def test_store_crud(self):
        # 1. Add
        mid = self.store.add_memory(
            content="User prefers Python for data science and AI.",
            metadata={"category": "preference"}
        )
        self.assertIsNotNone(mid)
        self.assertEqual(self.store.count(), 1)

        # 2. Get
        mem = self.store.get_memory(mid)
        self.assertIsNotNone(mem)
        self.assertEqual(mem["content"], "User prefers Python for data science and AI.")
        self.assertEqual(mem["metadata"]["category"], "preference")

        # 3. Query
        results = self.store.query_memories("What programming language does user like?", n_results=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], mid)

        # 4. Update
        self.store.update_memory(mid, metadata={"category": "preference", "access_count": 5})
        mem_updated = self.store.get_memory(mid)
        self.assertEqual(mem_updated["metadata"]["access_count"], 5)

        # 5. Delete
        self.store.delete_memory(mid)
        self.assertEqual(self.store.count(), 0)

    def test_semantic_retrieval_and_prompt_formatting(self):
        self.store.add_memory("User works at an AI research institute.")
        self.store.add_memory("User has a pet dog named Max.")
        self.store.add_memory("User is allergic to peanuts.")

        context, memories = self.retriever.get_context("Tell me about the user's pets")
        self.assertGreaterEqual(len(memories), 1)
        self.assertIn("Max", context)
        self.assertIn("### Relevant Past Memories", context)

        # Verify access metadata was incremented
        dog_mem = [m for m in memories if "Max" in m["content"]][0]
        refetched = self.store.get_memory(dog_mem["id"])
        self.assertEqual(refetched["metadata"]["access_count"], 1)

    def test_extractor_json_parsing(self):
        mock_output_json = '{"facts": ["User likes dark mode UI", "User is studying neural networks"]}'
        extracted = self.extractor._parse_json_facts(mock_output_json)
        self.assertEqual(len(extracted), 2)
        self.assertEqual(extracted[0], "User likes dark mode UI")

        # Test array format fallback
        mock_array = '["User lives in New York", "User speaks French"]'
        extracted_array = self.extractor._parse_json_facts(mock_array)
        self.assertEqual(len(extracted_array), 2)
        self.assertEqual(extracted_array[0], "User lives in New York")

    def test_chat_api_endpoints(self):
        client = TestClient(app)

        # 1. Direct memory insert
        res_mem = client.post("/chat/memories", json={"content": "User loves robotics", "category": "interest"})
        self.assertEqual(res_mem.status_code, 200)

        # 2. List memories
        res_list = client.get("/chat/memories")
        self.assertEqual(res_list.status_code, 200)
        self.assertGreaterEqual(len(res_list.json()), 1)

        # 3. Stats
        res_stats = client.get("/chat/stats")
        self.assertEqual(res_stats.status_code, 200)
        self.assertIn("total_memories", res_stats.json())

        # 4. Chat endpoint with memory retrieval
        res_chat = client.post("/chat", json={"message": "What is my interest?"})
        self.assertEqual(res_chat.status_code, 200)
        self.assertIn("response", res_chat.json())


if __name__ == "__main__":
    unittest.main()
