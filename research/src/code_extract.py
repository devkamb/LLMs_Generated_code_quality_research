# research/src/code_extract.py
import re

def extract_python_block(text: str) -> str:
    """Extract ```python ...``` (preferred) or plain ``` ... ``` fenced block."""
    m = re.search(r"```python\s+(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if not m:
        m = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    if not m:
        raise ValueError("No fenced code block found.")
    return m.group(1).strip()
