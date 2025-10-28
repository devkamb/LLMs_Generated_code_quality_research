import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        self.conv_transpose = jax.nn.ConvTranspose3D(in_channels, out_channels, kernel_size, strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)), output_padding=(output_padding, output_padding, output_padding))
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)

    def forward(self, x, add_input):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (jnp.ndarray): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D, H, W).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_channels, D, H, W) after HardSwish activation.
        """
        x = self.conv_transpose(x)
        x = x + add_input
        x = x * jax.nn.hardswish(x)
        return x


batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W), jnp.random.rand(batch_size, out_channels, D * stride, H * stride, W * stride)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]