import jax.numpy as jnp
import jax

# Fixed, trainable-False parameters from the original PyTorch model
_s = jnp.array([1.2, -0.7, 0.5], dtype=jnp.float32)
_b = jnp.array([-0.2, 0.2, 0.0], dtype=jnp.float32)

def forward(x):
    """
    x : jax.numpy.ndarray float32, shape (..., 3)
    Returns : same shape & dtype as x
    """
    return x * _s + _b

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)      # deterministic
    return np.asarray(y, dtype=np.float32)