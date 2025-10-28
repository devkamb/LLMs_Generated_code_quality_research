import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int = 1
    padding: int = 0

    def setup(self):
        self.avg_pool = nn.avg_pool1d(kernel_size=self.kernel_size, strides=self.stride, padding=self.padding)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.avg_pool(x)

batch_size = 64
in_channels = 128
input_length = 65536
kernel_size = 8
stride = 1
padding = 4

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, input_length))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]