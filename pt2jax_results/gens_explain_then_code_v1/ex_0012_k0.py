import jax
import jax.numpy as jnp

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
    Q = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, num_heads, sequence_length, embedding_dimension), dtype=jnp.float16)
    K = jax.random.uniform(jax.random.PRNGKey(1), (batch_size, num_heads, sequence_length, embedding_dimension), dtype=jnp.float16)
    V = jax.random.uniform(jax.random.PRNGKey(2), (batch_size, num_heads, sequence_length, embedding_dimension), dtype=jnp.float16)
    return [Q, K, V]

def get_init_inputs():
    return []