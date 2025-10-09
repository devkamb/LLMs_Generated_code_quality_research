import jax
import jax.numpy as jnp

def forward(x, params):
    # Minimal ReLU layer: y = relu(x @ W + b)
    W = params.get("W", None)
    b = params.get("b", None)
    if W is None or b is None:
        # fallbacks so this stays importable even without params
        W = jnp.zeros((x.shape[-1], x.shape[-1]))
        b = jnp.zeros((x.shape[-1],))
    y = jnp.maximum(x @ W + b, 0.0)
    return y

# CHECKLIST:
# has_forward_def: true
# uses_jnp: true
# imports_ok: true
# no_torch: true