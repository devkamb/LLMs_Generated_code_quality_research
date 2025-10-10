import os, json
from typing import Dict, Any

# repo root (research/src -> .. -> ..)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def load_openrouter_config() -> Dict[str, Any]:
    """
    Priority:
      1) OPENROUTER_CONFIG_FILE (JSON path)
      2) secrets/openrouter.json (at repo root)
      3) Env vars override file values if present
    """
    file_path = os.getenv("OPENROUTER_CONFIG_FILE") or os.path.join(PROJECT_ROOT, "secrets", "openrouter.json")
    file_cfg = _read_json(file_path) if os.path.exists(file_path) else {}

    env_cfg = {
        k: v for k, v in {
            "api_key": os.getenv("OPENROUTER_API_KEY"),
            "model": os.getenv("OPENROUTER_MODEL"),
            "base_url": os.getenv("OPENROUTER_BASE_URL"),
            "timeout": os.getenv("OPENROUTER_TIMEOUT"),
            "temperature": os.getenv("OPENROUTER_TEMPERATURE"),
            "max_tokens": os.getenv("OPENROUTER_MAX_TOKENS"),
            "http_referer": os.getenv("OPENROUTER_HTTP_REFERER"),
            "x_title": os.getenv("OPENROUTER_X_TITLE"),
        }.items() if v not in (None, "")
    }

    cfg = {**file_cfg, **env_cfg}
    if "timeout" in cfg: cfg["timeout"] = int(cfg["timeout"])
    if "temperature" in cfg: cfg["temperature"] = float(cfg["temperature"])
    if "max_tokens" in cfg: cfg["max_tokens"] = int(cfg["max_tokens"])
    return cfg
