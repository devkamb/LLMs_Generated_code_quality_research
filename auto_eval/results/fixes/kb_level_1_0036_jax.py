import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int
    padding: str
    dilation: int

    def setup(self):
        self.maxpool = nn.MaxPool2D(kernel_size=self.kernel_size, strides=self.stride, padding=self.padding, dilation=self.dilation)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.maxpool(x)

batch_size = 32
channels = 64
height = 512
width = 512
kernel_size = 4
stride = 1
padding = 'SAME'
dilation = 1

def get_inputs():
    x = jnp.random.rand(batch_size, channels, height, width).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]