from src.output_validator import validate, ValidationReport

GOOD = """
import jax
import jax.numpy as jnp

class Model:
    def __init__(self):
        pass
    def forward(self, x, params=None):
        return x + 1
"""

BAD_TORCH = """
import torch
class Model:
    def forward(self, x):
        return x
"""

NO_FORWARD = """
class Model:
    def __init__(self):
        pass
"""

def test_validate_good():
    rep: ValidationReport = validate([{"role":"assistant","content":GOOD}])
    assert rep.syntax_ok
    assert rep.has_forward
    assert rep.imports_ok
    assert rep.no_forbidden

def test_reject_torch():
    rep: ValidationReport = validate([{"role":"assistant","content":BAD_TORCH}])
    assert not rep.no_forbidden

def test_missing_forward():
    rep: ValidationReport = validate([{"role":"assistant","content":NO_FORWARD}])
    assert not rep.has_forward
