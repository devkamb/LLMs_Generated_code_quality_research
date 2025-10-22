# backend/src/code_extract.py
import re

def extract_python_block(text: str) -> str:
    """Extracts first fenced ```python``` block from model output."""
    import re
    match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    else:
        print("[Warn] No fenced code block found — skipping sample.")
        return ""   # ← return empty instead of raising ValueError
