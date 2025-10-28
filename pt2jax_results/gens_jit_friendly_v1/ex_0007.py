import jax
import jax.numpy as jnp

def avg_pool_1d(x: jnp.ndarray, kernel_size: int, stride: int = 1, padding: int = 0) -> jnp.ndarray:
    """
    Applies 1D Average Pooling to the input tensor.

    Args:
        x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, input_length).
        kernel_size (int): Size of the pooling window.
        stride (int, optional): Stride of the pooling operation. Defaults to 1.
        padding (int, optional): Padding applied to the input tensor. Defaults to 0.

    Returns:
        jnp.ndarray: Output tensor with 1D Average Pooling applied, shape (batch_size, in_channels, output_length).
    """
    x_padded = jnp.pad(x, ((0, 0), (0, 0), (padding, padding)), mode='constant')
    output_length = (x_padded.shape[2] - kernel_size) // stride + 1
    pooled = jnp.array([
        jnp.mean(x_padded[:, :, i:i + kernel_size], axis=2)
        for i in range(0, output_length * stride, stride)
    ])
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