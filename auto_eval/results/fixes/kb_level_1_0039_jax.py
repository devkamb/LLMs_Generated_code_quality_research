import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int = None
    padding: int = 0

    def setup(self):
        self.avg_pool = nn.avg_pool

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.avg_pool(
            x,
            window_shape=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride) if self.stride is not None else (self.kernel_size, self.kernel_size),
            padding=((self.padding, self.padding), (self.padding, self.padding))
        )

batch_size = 16
channels = 64
height = 2048
width = 2048
kernel_size = 11

def get_inputs():
    x = jnp.random.rand(batch_size, channels, height, width).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [kernel_size]