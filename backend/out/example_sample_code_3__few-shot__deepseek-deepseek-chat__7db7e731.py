```python
import jax.numpy as jnp
import jax
import numpy as np

def forward(x):
    gate = jax.nn.sigmoid(x)
    return gate * (x + 0.25)

def forward_np(x_np):
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)
```