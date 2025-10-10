# research/src/output_validator.py
import ast
import re
from dataclasses import dataclass

FORBIDDEN = ("import torch", "from torch", "import tensorflow", "from tensorflow")

@dataclass
class ValidationReport:
    syntax_ok: bool
    has_forward: bool
    imports_ok: bool
    no_forbidden: bool
    details: str = ""

def _has_forward_signature(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "forward":
            # parameters must be exactly (x, params)
            args = [a.arg for a in n.args.args]
            return args[:2] == ["x", "params"]
    return False

def _imports_ok(code: str) -> bool:
    return ("import jax" in code) and ("import jax.numpy as jnp" in code)

def _no_forbidden(code: str) -> bool:
    return not any(tok in code for tok in FORBIDDEN)

def validate_generated_code(code: str) -> ValidationReport:
    try:
        tree = ast.parse(code)
        syntax_ok = True
    except SyntaxError as e:
        return ValidationReport(False, False, False, False, details=f"SyntaxError: {e}")

    has_fwd = _has_forward_signature(tree)
    imports_ok = _imports_ok(code)
    no_bad = _no_forbidden(code)

    return ValidationReport(syntax_ok, has_fwd, imports_ok, no_bad)
