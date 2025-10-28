import jax
import jax.numpy as jnp
from jax import random
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int = None
    padding: int = 0

    def setup(self):
        self.avg_pool = nn.avg_pool3d(kernel_size=self.kernel_size, strides=self.stride or self.kernel_size, padding=self.padding)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.avg_pool(x)

batch_size = 16
channels = 32
depth = 128
height = 128
width = 256
kernel_size = 3
stride = 2
padding = 1

def get_inputs():
    x = random.uniform(random.PRNGKey(0), (batch_size, channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]