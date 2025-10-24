import numpy as np
import jax
import jax.numpy as jnp
import jax.nn

# Constant parameters (same values as in the PyTorch model)
W1 = jnp.array([[ 0.2, -0.1,  0.4],
                [ 0.3,  0.5,  0.1],
                [-0.4,  0.6,  0.2]], dtype=jnp.float32)
b1 = jnp.array([ 0.0,  0.1, -0.1], dtype=jnp.float32)

W2 = jnp.array([[ 0.1,  0.0, -0.2],
                [ 0.3,  0.4,  0.5],
                [ 0.2, -0.3,  0.6]], dtype=jnp.float32)
b2 = jnp.array([ 0.05, 0.0, -0.05], dtype=jnp.float32)

def forward(x):
    """
    x : jax.numpy.ndarray, shape (..., 3), dtype float32
    returns : jax.numpy.ndarray, shape (..., 3), dtype float32
    """
    h = jax.nn.relu(jnp.dot(x, W1) + b1)
    y = jnp.dot(h, W2) + b2
    return y

def forward_np(x_np):
    """
    x_np : numpy.ndarray (float32)
    returns : numpy.ndarray (float32)
    """
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)