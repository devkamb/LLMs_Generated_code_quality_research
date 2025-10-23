 ```python
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from functools import partial

class Model:
    def setup(self):
        self.dense = partial(jnp.dot, axes=2)

    def forward(self, A, B):
        return self.dense(A, B)

def forward_np(model, A_np, B_np):
    key = jr.PRNGKey(0)
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)

    model.init(key, A, B)
    carry = model.apply(None, model.initialized_parameters, (A, B))
    C, = carry

    return np.asarray(C, dtype=np.float32)

def get_inputs():
    A = np.random.rand(N, N).astype(np.float32)
    B = np.random.rand(N, N).astype(np.float32)
    return [A, B]

def get_init_inputs():
    return []

N = 2048 * 2
```