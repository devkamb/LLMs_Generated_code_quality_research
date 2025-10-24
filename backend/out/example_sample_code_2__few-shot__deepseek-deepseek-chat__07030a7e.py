```python
import jax.numpy as jnp
import jax
import numpy as np

class Model:
    def __init__(self):
        W = jnp.array([[0.5, 0.1, -0.2],
                       [0.3, 0.7,  0.4],
                       [-0.6, 0.2, 0.9]], dtype=jnp.float32)
        b = jnp.array([-0.1, 0.05, 0.0], dtype=jnp.float32)
        self.W = W
        self.b = b

    def forward(self, x):
        h = jax.nn.tanh(x)
        return h @ self.W + self.b

def get_inputs():
    key = jax.random.PRNGKey(1)
    x = jax.random.uniform(key, shape=(2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return []

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = Model().forward(x)
    return np.asarray(y, dtype=np.float32)
```