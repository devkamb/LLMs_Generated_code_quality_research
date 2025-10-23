"""
Optional pytest that your parity_update.py relies on conceptually.
It demonstrates forward parity via a shared numpy bridge.

Run:
  pytest backend/src/tests/test_parity_basic.py -q
"""
import importlib.util, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TORCH_REF = ROOT / "examples" / "torch_ref_impl.py"
JAX_OUT   = ROOT / "out" / "pytorch_snip__few-shot__openai-o3__XXXX.py"  # replace with a real filename

def _import(p: Path):
    spec = importlib.util.spec_from_file_location(p.stem, str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_forward_parity():
    ref = _import(TORCH_REF)
    cand = _import(JAX_OUT)
    np.random.seed(0)
    x = np.random.randn(2,3).astype(np.float32)
    y_ref = ref.forward_np(x)
    y_cand = cand.forward_np(x)
    assert y_ref.shape == y_cand.shape
    assert np.allclose(y_ref, y_cand, atol=1e-5, rtol=1e-4)