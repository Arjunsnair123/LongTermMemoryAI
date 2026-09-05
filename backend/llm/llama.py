import os
from typing import List, Dict, Optional, Any
import ollama


class OllamaClient:
    """Client for interacting with local Ollama LLM models."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        host: Optional[str] = None,
    ):
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.client = ollama.Client(host=self.host)

    def chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        format: Optional[str] = None,
    ) -> str:
        """
        Sends conversation messages to Ollama and returns the assistant's reply text.

        :param messages: List of message dicts, e.g. [{"role": "user", "content": "hello"}]
        :param system_prompt: Optional system prompt to prepend.
        :param options: Optional generation parameters (temperature, num_ctx, etc.)
        :param format: Optional format (e.g. "json" for structured output).
        :return: Generated response string
        """
        payload_messages: List[Dict[str, str]] = []

        if system_prompt:
            payload_messages.append({"role": "system", "content": system_prompt})

        payload_messages.extend(messages)

        try:
            kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "messages": payload_messages,
                "options": options,
            }
            if format:
                kwargs["format"] = format

            response = self.client.chat(**kwargs)

            if isinstance(response, dict):
                return response.get("message", {}).get("content", "")
            return response.message.content
        except Exception as e:
            raise RuntimeError(f"Failed to communicate with Ollama at {self.host}: {str(e)}") from e


# Shared default client instance
llm_client = OllamaClient()
