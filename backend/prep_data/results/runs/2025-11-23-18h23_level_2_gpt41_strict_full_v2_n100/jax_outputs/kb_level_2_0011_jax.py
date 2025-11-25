import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a convolution, applies ReLU, and adds a bias term.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=False,
            padding='VALID'
        )(x)
        x = jax.nn.relu(x)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        x = x + bias
        return x

batch_size = 128
in_channels  = 64  
out_channels = 128  
height = width = 128
kernel_size = 3
bias_shape = (out_channels, 1, 1)

def get_inputs():
    # Flax expects NHWC by default, but we use NCHW to match PyTorch, so set data_format in Conv if needed.
    # Here, we use NCHW to match the original.
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]