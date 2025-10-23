import jax
import jax.numpy as jnp

def forward(A, B):
    return jnp.matmul(A, B)

def forward_np(A_np, B_np):
    import numpy as np, jax.numpy as jnp
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)
    C = forward(A, B)
    return np.asarray(C, dtype=np.float32)

N = 2048 * 2

def get_inputs():
    key = jax.random.PRNGKey(0)
    key1, key2 = jax.random.split(key)
    A = jax.random.uniform(key1, (N, N), minval=0.0, maxval=1.0, dtype=jnp.float32)
    B = jax.random.uniform(key2, (N, N), minval=0.0, maxval=1.0, dtype=jnp.float32)
    return [A, B]

def get_init_inputs():
    return []