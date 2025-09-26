import json
import os
from pathlib import Path
from typing import Dict, Any, Optional
from platformdirs import user_config_dir
import base64
import hashlib
import os as _os
from datetime import datetime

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

# New: username/password hash/salt + GCP project
def set_username(username: str) -> None:
    cfg = load_config()
    cfg["username"] = username.strip()
    save_config(cfg)

def get_username(cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    cfg = cfg or load_config()
    return cfg.get("username")

def _hash_password(password: str) -> Dict[str, str]:
    salt = _os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return {
        "salt": base64.b64encode(salt).decode("utf-8"),
        "hash": base64.b64encode(dk).decode("utf-8"),
    }

def _verify_password(password: str, salt_b64: str, hash_b64: str) -> bool:
    try:
        salt = base64.b64decode(salt_b64.encode("utf-8"))
        expected = base64.b64decode(hash_b64.encode("utf-8"))
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
        return hashlib.compare_digest(dk, expected)
    except Exception:
        return False

def set_password(password: str) -> None:
    cfg = load_config()
    ph = _hash_password(password)
    cfg["password_salt"] = ph["salt"]
    cfg["password_hash"] = ph["hash"]
    save_config(cfg)

def get_gcp_project_id(cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    cfg = cfg or load_config()
    return cfg.get("gcp_project_id")

def set_gcp_project_id(project_id: str) -> None:
    cfg = load_config()
    cfg["gcp_project_id"] = project_id.strip()
    save_config(cfg)

# New: Firestore upload of user document
def push_user_to_firestore(cfg: Optional[Dict[str, Any]] = None) -> bool:
    cfg = cfg or load_config()
    username = cfg.get("username")
    api_key = cfg.get("openai_api_key")
    salt = cfg.get("password_salt")
    pwd_hash = cfg.get("password_hash")
    project_id = cfg.get("gcp_project_id")
    if not (username and api_key and salt and pwd_hash and project_id):
        return False
    try:
        from google.cloud import firestore  # defer import
        client = firestore.Client(project=project_id)
        doc_ref = client.collection("framework_translator_users").document(username)
        doc_ref.set(
            {
                "username": username,
                "password_salt": salt,
                "password_hash": pwd_hash,
                "openai_api_key": api_key,
                "created_at": datetime.utcnow().isoformat() + "Z",
                "model": cfg.get("model"),
            },
            merge=True,
        )
        return True
    except Exception:
        return False
