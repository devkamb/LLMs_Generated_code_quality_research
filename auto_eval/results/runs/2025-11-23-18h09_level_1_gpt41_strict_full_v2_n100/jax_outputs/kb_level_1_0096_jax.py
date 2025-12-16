import jax
import jax.numpy as jnp

class Model:
    def __init__(self):
        pass

    def __call__(self, Q: jnp.ndarray, K: jnp.ndarray, V: jnp.ndarray) -> jnp.ndarray:
        # Q, K, V: (batch, heads, seq, dim)
        # Compute attention scores
        d = Q.shape[-1]
        attn_scores = jnp.einsum('bhqd,bhkd->bhqk', Q, K) / jnp.sqrt(d)
        attn_weights = jax.nn.softmax(attn_scores, axis=-1)
        out = jnp.einsum('bhqk,bhkd->bhqd', attn_weights, V)
        return out

batch_size = 32
num_heads = 32
sequence_length = 512
embedding_dimension = 1024

def get_inputs():
    key = jax.random.PRNGKey(0)
    Q = jax.random.uniform(
        key, 
        (batch_size, num_heads, sequence_length, embedding_dimension), 
        dtype=jnp.float16
    )
    key, subkey = jax.random.split(key)
    K = jax.random.uniform(
        subkey, 
        (batch_size, num_heads, sequence_length, embedding_dimension), 
        dtype=jnp.float16
    )
    key, subkey = jax.random.split(key)
    V = jax.random.uniform(
        subkey, 
        (batch_size, num_heads, sequence_length, embedding_dimension), 
        dtype=jnp.float16
    )
    return [Q, K, V]

def get_init_inputs():
    return []