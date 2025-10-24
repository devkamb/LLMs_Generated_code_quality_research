import jax.numpy as jnp
import jax
import numpy as np

def forward(x):
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True) + 1e-6
    return (x - mean) / std

def forward_np(x_np):
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)