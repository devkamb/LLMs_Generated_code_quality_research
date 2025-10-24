```python
import jax.numpy as jnp
import jax
import numpy as np

class Model:
    def __init__(self):
        self.W = jnp.array([[0.5, 0.1, -0.2],
                            [0.3, 0.7,  0.4],
                            [-0.6, 0.2, 0.9]], dtype=jnp.float32)
        self.b = jnp.array([-0.1, 0.05, 0.0], dtype=jnp.float32)

    def forward(self, x):
        h = jax.nn.tanh(x)
        return jnp.dot(h, self.W) + self.b

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = Model().forward(x)
    return np.asarray(y, dtype=np.float32)
```