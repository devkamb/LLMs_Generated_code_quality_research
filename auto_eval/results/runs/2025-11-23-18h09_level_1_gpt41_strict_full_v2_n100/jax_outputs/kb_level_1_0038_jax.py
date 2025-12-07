import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs 1D Average Pooling.
    """
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        """
        Initializes the 1D Average Pooling layer.

        Args:
            kernel_size (int): Size of the pooling window.
            stride (int, optional): Stride of the pooling operation. Defaults to 1.
            padding (int, optional): Padding applied to the input tensor. Defaults to 0.
        """
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies 1D Average Pooling to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, input_length).

        Returns:
            jnp.ndarray: Output tensor with 1D Average Pooling applied, shape (batch_size, in_channels, output_length).
        """
        # x: (batch, channels, length)
        batch_size, in_channels, input_length = x.shape

        # Pad along the last dimension (length)
        if self.padding > 0:
            pad_width = [(0, 0), (0, 0), (self.padding, self.padding)]
            x = jnp.pad(x, pad_width, mode='constant', constant_values=0)

        # Calculate output length
        L_in = x.shape[2]
        kernel_size = self.kernel_size
        stride = self.stride
        output_length = (L_in - kernel_size) // stride + 1

        # Use jax.lax.reduce_window to perform average pooling
        window_shape = (1, 1, kernel_size)
        window_strides = (1, 1, stride)
        pooled = jax.lax.reduce_window(
            x,
            0.0,
            jax.lax.add,
            window_shape,
            window_strides,
            padding='VALID'
        )
        pooled = pooled / kernel_size
        return pooled

batch_size = 64
in_channels = 128
input_length = 65536
kernel_size = 8
stride = 1
padding = 4

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, input_length))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]