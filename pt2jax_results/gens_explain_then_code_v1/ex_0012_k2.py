import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self):
        pass

    def __call__(self, Q: jnp.ndarray, K: jnp.ndarray, V: jnp.ndarray) -> jnp.ndarray:
        out = jax.nn.scaled_dot_product_attention(Q, K, V)
        return out

batch_size = 32
num_heads = 32
sequence_length = 512
embedding_dimension = 1024

def get_inputs():
    key = random.PRNGKey(0)
    Q = random.uniform(key, (batch_size, num_heads, sequence_length, embedding_dimension), dtype=jnp.float16)
    K = random.uniform(key, (batch_size, num_heads, sequence_length, embedding_dimension), dtype=jnp.float16)
    V = random.uniform(key, (batch_size, num_heads, sequence_length, embedding_dimension), dtype=jnp.float16)
    return [Q, K, V]

def get_init_inputs():
    return []