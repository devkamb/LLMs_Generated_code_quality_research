import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, global average pooling, adds a bias, applies log-sum-exp, sum, and multiplication.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x):
        # ConvTranspose2d in PyTorch: (N, C_in, H, W) -> (N, C_out, H_out, W_out)
        # Flax ConvTranspose: (N, H, W, C_in) -> (N, H_out, W_out, C_out)
        # So we need to transpose input and output accordingly
        x = jnp.transpose(x, (0, 2, 3, 1))  # (N, H, W, C_in)
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=False,
            name='conv_transpose'
        )(x)
        x = jnp.transpose(x, (0, 3, 1, 2))  # (N, C_out, H_out, W_out)

        # Global average pooling over H and W
        x = jnp.mean(x, axis=(2, 3), keepdims=True)

        # Add bias (broadcasted)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        x = x + bias

        # Log-sum-exp over channel dimension
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)

        # Sum over H and W
        x = jnp.sum(x, axis=(2, 3))

        # Multiply by 10.0
        x = x * 10.0
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height = width = 512
kernel_size = 3
bias_shape = (out_channels, 1, 1)

def get_inputs():
    # Return a list with a single input array, shape (batch_size, in_channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]