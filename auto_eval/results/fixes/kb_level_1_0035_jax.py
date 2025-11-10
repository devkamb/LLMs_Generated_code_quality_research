import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    return_indices: bool = False

    def setup(self):
        self.maxpool = nn.MaxPool1D(
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            return_indices=self.return_indices
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.maxpool(x)

batch_size = 64
features = 192
sequence_length = 65536

kernel_size = 8
stride = 1
padding = 4
dilation = 3
return_indices = False

def get_inputs():
    x = jnp.random.rand(batch_size, sequence_length, features).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation, return_indices]