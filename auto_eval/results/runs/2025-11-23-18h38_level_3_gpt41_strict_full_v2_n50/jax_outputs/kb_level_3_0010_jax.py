import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    input_size: int
    layer_sizes: list
    output_size: int

    @nn.compact
    def __call__(self, x):
        current_input_size = self.input_size
        for layer_size in self.layer_sizes:
            x = nn.Dense(features=layer_size)(x)
            x = nn.relu(x)
            current_input_size = layer_size
        x = nn.Dense(features=self.output_size)(x)
        return x

# Test code
batch_size = 128
input_size = 16384
layer_sizes = [16384, 16384]
output_size = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, layer_sizes, output_size]