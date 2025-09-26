import json
import os
from pathlib import Path
from typing import Dict, Any, Optional
from platformdirs import user_config_dir

APP_NAME = "framework-translator"
APP_AUTHOR = "eitantuchin"

def _config_path() -> Path:
    cfg_dir = Path(user_config_dir(APP_NAME, APP_AUTHOR))
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir / "config.json"

def load_config() -> Dict[str, Any]:
    path = _config_path()
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}

def save_config(cfg: Dict[str, Any]) -> None:
    path = _config_path()
    path.write_text(json.dumps(cfg, indent=2))

def get_api_key(cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    cfg = cfg or load_config()
    # Env takes precedence if set
    return os.environ.get("OPENAI_API_KEY") or cfg.get("openai_api_key")

def set_api_key(key: str) -> None:
    cfg = load_config()
    cfg["openai_api_key"] = key.strip()
    save_config(cfg)

def get_model_id(cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    cfg = cfg or load_config()
    return cfg.get("model")

def set_model_id(model_id: str) -> None:
    cfg = load_config()
    cfg["model"] = model_id.strip()
    save_config(cfg)
