```python
import jax.numpy as jnp
import jax
from jax import random
import numpy as np

class Model:
    def __init__(self):
        W = jnp.array([[ 0.4, -0.2, 0.6],
                       [-0.1,  0.3, 0.2],
                       [ 0.5,  0.1, 0.0]], dtype=jnp.float32)
        b = jnp.array([0.05, -0.15, 0.2], dtype=jnp.float32)
        self.W = W
        self.b = b

    def forward(self, x):
        z = x @ self.W + self.b
        return jax.nn.sigmoid(z)

def get_inputs():
    key = random.PRNGKey(9)
    x = random.uniform(key, (2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs(): return []

def forward_np(x_np):
    model = Model()
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = model.forward(x)
    return np.asarray(y, dtype=np.float32)
```