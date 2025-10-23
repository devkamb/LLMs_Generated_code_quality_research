import jax
import jax.numpy as jnp

N = 2048 * 2

def forward(A, B):
    return jnp.matmul(A, B)

def forward_np(x_np):
    import numpy as np
    import jax
    import jax.numpy as jnp
    A_np, B_np = x_np
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)
    y = forward(A, B)
    return np.asarray(y, dtype=np.float32)

def get_inputs():
    key = jax.random.PRNGKey(0)
    key1, key2 = jax.random.split(key)
    A = jax.random.uniform(key1, (N, N), dtype=jnp.float32)
    B = jax.random.uniform(key2, (N, N), dtype=jnp.float32)
    return [A, B]

def get_init_inputs():
    return []