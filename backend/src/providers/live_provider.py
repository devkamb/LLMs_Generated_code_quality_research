# backend/src/providers/live_provider.py
from typing import List, Dict
import os

class LiveProvider:
    """
    Placeholder for a real API call.
    Safe-by-default: raises until you configure keys and a client.
    """
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        # self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # example
        # TODO: wire a real client here when you're ready.

    def generate(self, messages: List[Dict[str, str]]) -> str:
        raise RuntimeError(
            "LiveProvider not configured. Set your API key(s) and implement the call here."
        )
