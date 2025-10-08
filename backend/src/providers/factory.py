# backend/src/providers/factory.py
from dotenv import load_dotenv
load_dotenv()  # this loads variables from .env automatically

from typing import Literal
from src.providers.mock_provider import MockProvider   # ⬅️ was backend.src...
from src.providers.live_provider import LiveProvider   # ⬅️ was backend.src...

Mode = Literal["mock", "live"]

def get_provider(mode: Mode = "mock"):
    if mode == "live":
        return LiveProvider()
    return MockProvider()
