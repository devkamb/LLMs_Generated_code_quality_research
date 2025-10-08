import json, os, hashlib
from pathlib import Path

CACHE_PATH = Path(__file__).resolve().parent.parent / "results" / "cache.json"

def _hash_key(prompt_name: str, input_text: str) -> str:
    """Create a unique hash key for a prompt + input combo."""
    key = f"{prompt_name}-{input_text}"
    return hashlib.md5(key.encode()).hexdigest()

def load_cache() -> dict:
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r") as f:
            return json.load(f)
    return {}

def save_cache(cache: dict):
    os.makedirs(CACHE_PATH.parent, exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)

def get_cached(prompt_name: str, input_text: str):
    cache = load_cache()
    key = _hash_key(prompt_name, input_text)
    return cache.get(key)

def set_cache(prompt_name: str, input_text: str, output_text: str):
    cache = load_cache()
    key = _hash_key(prompt_name, input_text)
    cache[key] = output_text
    save_cache(cache)
