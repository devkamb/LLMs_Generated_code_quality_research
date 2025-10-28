import jax
import jax.numpy as jnp

def avg_pool3d(x: jnp.ndarray, kernel_size: int, stride: int = None, padding: int = 0) -> jnp.ndarray:
    """
    Applies 3D Average Pooling to the input tensor.

    Args:
        x (jnp.ndarray): Input tensor of shape (batch_size, channels, depth, height, width).
        kernel_size (int): Size of the kernel to apply pooling.
        stride (int, optional): Stride of the pooling operation. Defaults to None, which uses the kernel size.
        padding (int, optional): Padding to apply before pooling. Defaults to 0.

    Returns:
        jnp.ndarray: Output tensor with Average Pooling applied, shape depends on kernel_size, stride and padding.
    """
    return jax.nn.avg_pool3d(x, kernel_size=kernel_size, strides=stride or kernel_size, padding=padding)

batch_size = 16
channels = 32
depth = 128
height = 128
width = 256
kernel_size = 3
stride = 2
padding = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]