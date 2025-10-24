import jax.numpy as jnp
import jax.nn
import numpy as np
import jax

def forward(x):
    return jax.nn.softmax(2.0 * x - 0.5, axis=-1)

def forward_np(x_np):
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)