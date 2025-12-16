import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs 2D Average Pooling.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        """
        Initializes the Average Pooling layer.

        Args:
            kernel_size (int): Size of the pooling window.
            stride (int, optional): Stride of the pooling operation. Defaults to None (same as kernel_size).
            padding (int, optional): Padding applied to the input tensor. Defaults to 0.
        """
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies 2D Average Pooling to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, channels, height, width).

        Returns:
            jnp.ndarray: Output tensor with Average Pooling applied.
        """
        # x: (N, C, H, W)
        N, C, H, W = x.shape
        kH, kW = self.kernel_size, self.kernel_size
        sH, sW = self.stride, self.stride
        pH, pW = self.padding, self.padding

        # Pad input if needed
        if pH > 0 or pW > 0:
            # Pad only height and width dimensions
            pad_width = ((0,0), (0,0), (pH,pH), (pW,pW))
            x = jnp.pad(x, pad_width, mode='constant', constant_values=0)

        # Calculate output dimensions
        out_H = (x.shape[2] - kH) // sH + 1
        out_W = (x.shape[3] - kW) // sW + 1

        # Use jax.lax.reduce_window to perform average pooling
        window_shape = (1, 1, kH, kW)
        strides = (1, 1, sH, sW)
        pooled = jax.lax.reduce_window(
            x,
            0.0,
            jax.lax.add,
            window_shape,
            strides,
            padding='VALID'
        )
        # Divide by window size to get average
        pooled = pooled / (kH * kW)
        return pooled

batch_size = 16
channels = 64
height = 2048
width = 2048
kernel_size = 11

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size]