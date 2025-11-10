import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    kernel_size: int
    stride: int
    padding: int = 0
    dilation: int = 1
    return_indices: bool = False
    ceil_mode: bool = False

    def setup(self):
        self.maxpool = nn.max_pool3d

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.maxpool(
            x,
            window_shape=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=self.padding,
            dilation=(self.dilation, self.dilation, self.dilation),
            return_indices=self.return_indices,
            ceil_mode=self.ceil_mode
        )

batch_size = 16
channels = 32
dim1 = 128
dim2 = 128
dim3 = 128
kernel_size = 3
stride = 2
padding = 1
dilation = 1  # Set to 1 for standard max pooling

def get_inputs():
    x = jnp.random.rand(batch_size, channels, dim1, dim2, dim3).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]