import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, followed by max pooling, hardtanh activation, mean operation, and tanh activation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    maxpool_kernel_size: int
    maxpool_stride: int
    hardtanh_min: float
    hardtanh_max: float

    @nn.compact
    def __call__(self, x):
        # ConvTranspose2d in Flax: use nn.ConvTranspose
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            use_bias=True,
        )(x)
        # MaxPool2d
        x = nn.max_pool(
            x,
            window_shape=(self.maxpool_kernel_size, self.maxpool_kernel_size),
            strides=(self.maxpool_stride, self.maxpool_stride),
            padding='VALID'
        )
        # Hardtanh
        x = jnp.clip(x, self.hardtanh_min, self.hardtanh_max)
        # Mean over H and W (axes 2, 3), keepdim=True
        x = jnp.mean(x, axis=(2, 3), keepdims=True)
        # Tanh activation
        x = jnp.tanh(x)
        return x

batch_size = 128
in_channels  = 64  
out_channels = 64  
height = width = 256  
kernel_size  = 3
stride = 1
padding = 1
maxpool_kernel_size = 2
maxpool_stride = 2
hardtanh_min = -1
hardtanh_max = 1

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max]