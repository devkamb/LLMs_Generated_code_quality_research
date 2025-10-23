import jax
import jax.numpy as jnp

def forward(x):
    # x is a tuple or list: (A, B)
    A, B = x
    return jnp.matmul(A, B)

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    A_np, B_np = x_np
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)
    y = forward((A, B))
    return np.asarray(y, dtype=np.float32)