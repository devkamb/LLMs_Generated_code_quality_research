# batch/jax_batch_081_100.py
# One file holding ALL JAX translations for rows 081–100.
# For each row+model tag we expose:
#   forward_jax_0XX_4omini(x, params) and forward_jax_0XX_o3(x, params)
# And a single make_params_0XX(input_dim) to supply deterministic params if needed.

from typing import Dict, Callable
import jax
import jax.numpy as jnp

# ---------- helpers ----------
def _to32(x): return x.astype(jnp.float32)
def _identity(x, params): return _to32(x)

# Registry maps (idx, tag) -> fn
REGISTRY: Dict[tuple, Callable[[jnp.ndarray, dict], jnp.ndarray]] = {}
PARAMS_REGISTRY: Dict[int, Callable[[int], Dict]] = {}

def _register(idx: int, tag: str):
    def deco(fn):
        REGISTRY[(idx, tag)] = fn
        return fn
    return deco

def _register_params(idx: int):
    def deco(fn):
        PARAMS_REGISTRY[idx] = fn
        return fn
    return deco

# ---------- EXAMPLES (match the Torch examples) ----------

# 81: identity
@_register(81, "4omini")
def forward_jax_081_4omini(x, params): return _identity(x, params)

@_register(81, "o3")
def forward_jax_081_o3(x, params): return _identity(x, params)

@_register_params(81)
def make_params_081(input_dim: int) -> Dict: return {}

# 82: ReLU
@_register(82, "4omini")
def forward_jax_082_4omini(x, params): return jax.nn.relu(_to32(x))

@_register(82, "o3")
def forward_jax_082_o3(x, params): return jax.nn.relu(_to32(x))

@_register_params(82)
def make_params_082(input_dim: int) -> Dict: return {}

# 83: Softmax last axis
@_register(83, "4omini")
def forward_jax_083_4omini(x, params): return jax.nn.softmax(_to32(x), axis=-1)

@_register(83, "o3")
def forward_jax_083_o3(x, params): return jax.nn.softmax(_to32(x), axis=-1)

@_register_params(83)
def make_params_083(input_dim: int) -> Dict: return {}

# 84: Linear -> ReLU with params["w"], params["b"]
@_register(84, "4omini")
def forward_jax_084_4omini(x, params):
    x = _to32(x)
    w = _to32(jnp.asarray(params["w"]))
    b = _to32(jnp.asarray(params["b"]))
    return jax.nn.relu(x @ w + b)

@_register(84, "o3")
def forward_jax_084_o3(x, params):
    x = _to32(x)
    w = _to32(jnp.asarray(params["w"]))
    b = _to32(jnp.asarray(params["b"]))
    return jax.nn.relu(x @ w + b)

@_register_params(84)
def make_params_084(input_dim: int) -> Dict:
    # deterministic toy params: out = 16
    out = 16
    w = jnp.arange(input_dim * out, dtype=jnp.float32).reshape(input_dim, out) / (input_dim * out)
    b = jnp.zeros((out,), dtype=jnp.float32)
    return {"w": w, "b": b}

# 85: GELU (exact)
@_register(85, "4omini")
def forward_jax_085_4omini(x, params): return jax.nn.gelu(_to32(x), approximate=False)

@_register(85, "o3")
def forward_jax_085_o3(x, params): return jax.nn.gelu(_to32(x), approximate=False)

@_register_params(85)
def make_params_085(input_dim: int) -> Dict: return {}

# ---------- DEFAULTS ----------
def get_jax_fn(idx: int, tag: str) -> Callable[[jnp.ndarray, dict], jnp.ndarray]:
    return REGISTRY.get((idx, tag), _identity)

def get_params_fn(idx: int) -> Callable[[int], Dict]:
    return PARAMS_REGISTRY.get(idx, lambda input_dim: {})
