# research/src/providers/base.py
from typing import List, Dict, Protocol

class ChatProvider(Protocol):
    def generate(self, messages: List[Dict[str, str]]) -> str: ...
