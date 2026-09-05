import json
import re
from typing import List
from backend.llm.llama import llm_client

EXTRACTION_SYSTEM_PROMPT = """You are a Memory Extraction Assistant. Analyze the user's message and extract all enduring personal facts, identity details, career goals, and preferences.

Categories to extract:
1. Identity & Profile: Name, occupation, location, relationships (e.g. "my name is Abijith" -> "User's name is Abijith", "I am a student" -> "User is a student").
2. Goals & Ambitions: What the user aims, wants, plans, or dreams to do or become (e.g. "my aim is to become a doctor" -> "User wants to become a doctor").
3. Preferences & Skills: What the user likes, uses, loves, or practices (e.g. "I love Python" -> "User likes Python", "I am vegetarian" -> "User is vegetarian").

Schema:
{"facts": ["fact 1", "fact 2"]}

If the message is only a generic greeting, a pure question with no personal info, or contains no personal facts, return:
{"facts": []}"""


class MemoryExtractor:
    """Extracts enduring factual memories from conversation turns using the LLM."""

    def __init__(self):
        self.llm = llm_client

    def extract_memories(self, user_message: str, assistant_reply: str = "") -> List[str]:
        """
        Analyzes a conversation turn and returns a list of extracted memory strings.
        """
        if not user_message or not user_message.strip():
            return []

        user_prompt = f'User message: "{user_message.strip()}"'

        try:
            response = self.llm.chat(
                messages=[{"role": "user", "content": user_prompt}],
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
                format="json",
                options={"temperature": 0.0}
            )

            return self._parse_json_facts(response)
        except Exception as e:
            print(f"[MemoryExtractor] Extraction error: {e}")
            return []

    def _parse_json_facts(self, text: str) -> List[str]:
        """Parses the LLM output into a list of factual strings."""
        text = text.strip()
        if not text:
            return []

        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "facts" in parsed:
                facts = parsed["facts"]
                if isinstance(facts, list):
                    return [str(f).strip() for f in facts if str(f).strip()]
            elif isinstance(parsed, list):
                return [str(f).strip() for f in parsed if str(f).strip()]
        except Exception:
            pass

        # Regex fallback for JSON object with facts
        match = re.search(r'\{\s*"facts"\s*:\s*\[(.*?)\]\s*\}', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return [str(f).strip() for f in parsed.get("facts", []) if str(f).strip()]
            except Exception:
                pass

        return []


# Global shared extractor instance
memory_extractor = MemoryExtractor()
