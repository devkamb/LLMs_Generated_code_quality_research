# research/src/prompt_utils.py
import json
from typing import Dict, List
# research/src/prompt_utils.py
import re          
import json
from typing import Dict, List

try:
    import yaml
except Exception as e:
    raise RuntimeError("pyyaml is required. Add `pyyaml>=6.0` to requirements.txt") from e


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
    """
    Offline checks on the *instructions*, ignoring fenced code blocks.
    Only flag forbidden *import statements* (e.g., 'import torch' at line start),
    not sentences like 'Do NOT import torch'.
    """
    REQUIRED = [
        "def forward(x, params):",
        "import jax",
        "import jax.numpy as jnp",
    ]

    forbidden_stmt_re = re.compile(
        r'^\s*(?:from\s+torch\b|import\s+torch\b|from\s+tensorflow\b|import\s+tensorflow\b)',
        re.MULTILINE
    )

    full_text = "\n\n".join(m.get("content", "") for m in messages)

    # strip fenced code blocks like ```python ... ``` or ``` ... ```
    instructions_only = re.sub(r"```(?:\w+)?\s.*?```", "", full_text, flags=re.DOTALL)

    missing = [s for s in REQUIRED if s not in instructions_only]
    bad_lines = [m.group(0) for m in forbidden_stmt_re.finditer(instructions_only)]

    return {
        "ok": (len(missing) == 0 and len(bad_lines) == 0),
        "missing_required": missing,
        "forbidden_found": bad_lines,
        "chars": len(instructions_only),
    }



def to_json(messages: List[Dict[str, str]]) -> str:
    return json.dumps(messages, indent=2)
