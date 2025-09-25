# backend/src/prompt_utils.py
import json
from typing import Dict, List

try:
    import yaml  # requires pyyaml>=6.0
except Exception as e:
    raise RuntimeError("pyyaml is required. Add `pyyaml>=6.0` to requirements.txt") from e


def _render_vars(text: str, vars_map: Dict[str, str]) -> str:
    out = text
    for k, v in vars_map.items():
        out = out.replace("{{" + k + "}}", v)
    return out


def load_and_render(yaml_path: str, vars_map: Dict[str, str]) -> List[Dict[str, str]]:
    """Load a YAML template and return chat messages [{role, content}, ...]."""
    with open(yaml_path, "r") as f:
        doc = yaml.safe_load(f)
    messages = []
    for m in doc.get("messages", []):
        role = m.get("role", "user")
        content = _render_vars(m.get("content", ""), vars_map)
        messages.append({"role": role, "content": content})
    return messages


def lint_rendered(messages: List[Dict[str, str]]) -> Dict:
    """Offline checks to ensure the prompt requests the right contract."""
    REQUIRED = [
        "def forward(x, params):",
        "import jax",
        "import jax.numpy as jnp",
    ]
    FORBIDDEN = ["import torch", "from torch"]
    text = "\n\n".join(m.get("content", "") for m in messages)
    missing = [s for s in REQUIRED if s not in text]
    bad = [s for s in FORBIDDEN if s in text]
    return {"ok": (not missing and not bad), "missing_required": missing, "forbidden_found": bad, "chars": len(text)}


def to_json(messages: List[Dict[str, str]]) -> str:
    return json.dumps(messages, indent=2)
