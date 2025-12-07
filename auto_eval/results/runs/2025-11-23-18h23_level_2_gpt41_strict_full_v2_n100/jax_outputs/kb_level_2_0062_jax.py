import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Any, Callable

class Model(nn.Module):
    """
    A model that performs matrix multiplication, applies dropout, and then applies softmax.
    """
    in_features: int
    out_features: int
    dropout_p: float

    @nn.compact
    def __call__(self, x, *, train: bool, rng=None):
        x = nn.Dense(self.out_features)(x)
        x = nn.Dropout(rate=self.dropout_p, deterministic=not train)(x, deterministic=not train, rng=rng)
        x = nn.softmax(x, axis=1)  # Softmax over features
        return x

batch_size = 128
in_features = 16384
out_features = 16384
dropout_p = 0.2

def get_inputs():
    # Returns a list with a single JAX array of shape (batch_size, in_features)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_features))
    return [x]

def get_init_inputs():
    # Returns a list of model init arguments
    return [in_features, out_features, dropout_p]