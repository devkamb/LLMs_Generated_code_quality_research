import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int = 1
    padding: int = 0

    def setup(self):
        pass  # No need to set up avg_pool as it's called directly in __call__

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return nn.avg_pool(x, window_shape=self.kernel_size, strides=self.stride, padding='SAME')

batch_size = 64
in_channels = 128
input_length = 65536
kernel_size = 8
stride = 1
padding = 4

def get_inputs():
    x = jnp.random.rand(batch_size, in_channels, input_length).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]