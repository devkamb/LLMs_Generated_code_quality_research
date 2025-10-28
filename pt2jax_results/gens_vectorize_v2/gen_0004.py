import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a 3D transposed convolution, applies Softmax and Sigmoid.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        self.conv_transpose = jax.nn.ConvTranspose3D(in_channels, out_channels, kernel_size, strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)), output_padding=(output_padding, output_padding, output_padding), use_bias=bias)
        self.softmax = jax.nn.softmax
        self.sigmoid = jax.nn.sigmoid

    def forward(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, D, H, W).

        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_channels, D, H, W).
        """
        x = self.conv_transpose(x)
        x = self.softmax(x, axis=1)
        x = self.sigmoid(x)
        return x

batch_size = 16
in_channels = 32
out_channels = 64
D, H, W = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding]