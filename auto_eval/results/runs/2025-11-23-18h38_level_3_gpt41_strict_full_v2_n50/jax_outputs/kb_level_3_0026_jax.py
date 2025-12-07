import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    input_size: int
    hidden_size: int
    output_size: int

    @nn.compact
    def __call__(self, x, h0):
        """
        x: (seq_len, batch_size, input_size)
        h0: (batch_size, hidden_size)
        Returns: (seq_len, batch_size, output_size)
        """
        i2h = nn.Dense(self.hidden_size)
        h2o = nn.Dense(self.output_size)
        seq_len, batch_size, _ = x.shape
        hidden = h0

        def step_fn(carry, x_t):
            hidden = carry
            combined = jnp.concatenate([x_t, hidden], axis=1)
            hidden_new = jnp.tanh(i2h(combined))
            output = h2o(hidden_new)
            return hidden_new, output

        # Scan over time dimension (axis=0)
        _, outputs = jax.lax.scan(step_fn, hidden, x)
        return outputs  # (seq_len, batch_size, output_size)

# === Test configuration ===
batch_size = 8
input_size = 1024
hidden_size = 256
output_size = 128
sequence_length = 256

def get_inputs(key=None):
    if key is None:
        key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    x = jax.random.uniform(k1, (sequence_length, batch_size, input_size))
    h0 = jax.random.uniform(k2, (batch_size, hidden_size))
    return [x, h0]

def get_init_inputs():
    return [input_size, hidden_size, output_size]