import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a convolution, applies Mish, and another Mish.
    """
    in_channels: int
    out_channels: int
    kernel_size: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=True
        )(x)
        x = mish(x)
        x = mish(x)
        return x

def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))

batch_size   = 64  
in_channels  = 64  
out_channels = 128  
height = width = 256
kernel_size = 3

def get_inputs():
    # Flax expects NHWC by default, but we keep NCHW to match PyTorch logic.
    # We'll transpose to NHWC before passing to the model.
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    # Transpose to NHWC for Flax Conv2D
    x = jnp.transpose(x, (0, 2, 3, 1))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]