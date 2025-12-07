import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    input_size: int
    hidden_layer_sizes: list
    output_size: int

    @nn.compact
    def __call__(self, x):
        current_input_size = self.input_size
        for hidden_size in self.hidden_layer_sizes:
            x = nn.Dense(hidden_size)(x)
            x = nn.relu(x)
            current_input_size = hidden_size
        x = nn.Dense(self.output_size)(x)
        return x

# Test code
batch_size = 1024
input_size = 8192
hidden_layer_sizes = [1024] * 16  # deep network with wider layers
output_size = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_layer_sizes, output_size]