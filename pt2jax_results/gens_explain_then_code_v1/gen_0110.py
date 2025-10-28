import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int = None
    padding: int = 0
    dilation: int = 1
    return_indices: bool = False
    ceil_mode: bool = False

    def setup(self):
        self.maxpool = nn.MaxPool3D(
            kernel_size=self.kernel_size,
            strides=self.stride if self.stride is not None else self.kernel_size,
            padding=self.padding,
            dilation=self.dilation,
            return_indices=self.return_indices,
            ceil_mode=self.ceil_mode
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.maxpool(x)

batch_size = 16
channels = 32
dim1 = 128
dim2 = 128
dim3 = 128
kernel_size = 3
stride = 2
padding = 1
dilation = 3

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, dim1, dim2, dim3))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]