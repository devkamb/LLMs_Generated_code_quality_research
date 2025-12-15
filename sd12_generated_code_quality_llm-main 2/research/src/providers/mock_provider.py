# research/src/providers/mock_provider.py
from typing import List, Dict
from src.mock_llm import MockLLM    # ⬅️ was backend.src...

class MockProvider:
    def __init__(self):
        self._mock = MockLLM()

    def generate(self, messages: List[Dict[str, str]]) -> str:
        return self._mock.generate(messages)
