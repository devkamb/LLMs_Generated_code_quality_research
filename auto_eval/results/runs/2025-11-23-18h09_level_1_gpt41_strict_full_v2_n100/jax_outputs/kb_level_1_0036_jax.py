import jax
import jax.numpy as jnp

def max_pool2d(x, kernel_size, stride, padding, dilation):
    """
    Applies 2D max pooling to the input tensor.

    Args:
        x: Input tensor of shape (batch_size, channels, height, width).
        kernel_size: Size of the pooling window (int).
        stride: Stride of the pooling window (int).
        padding: Padding to be applied before pooling (int).
        dilation: Spacing between kernel elements (int).

    Returns:
        Output tensor after Max Pooling 2D, shape (batch_size, channels, pooled_height, pooled_width).
    """
    # JAX expects NHWC, so transpose from NCHW to NHWC
    x_nhwc = jnp.transpose(x, (0, 2, 3, 1))
    window_shape = (kernel_size, kernel_size)
    window_dilation = (dilation, dilation)
    strides = (stride, stride)
    # Padding: convert int to ((before, after), (before, after))
    if isinstance(padding, int):
        pad_hw = ((padding, padding), (padding, padding))
    else:
        pad_hw = padding
    # jax.lax.reduce_window expects padding as a list of (low, high) for each spatial dim
    padding_config = [(pad_hw[0][0], pad_hw[0][1]), (pad_hw[1][0], pad_hw[1][1])]
    # For batch and channel, no padding
    full_padding = [(0, 0), *padding_config, (0, 0)]
    out = jax.lax.reduce_window(
        x_nhwc,
        -jnp.inf,
        jax.lax.max,
        window_shape=(1, *window_shape, 1),
        strides=(1, *strides, 1),
        padding=full_padding,
        window_dilation=(1, *window_dilation, 1),
    )
    # Transpose back to NCHW
    out_nchw = jnp.transpose(out, (0, 3, 1, 2))
    return out_nchw

class Model:
    """
    Simple model that performs Max Pooling 2D.
    """
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        """
        Initializes the Max Pooling 2D layer.

        Args:
            kernel_size (int): Size of the pooling window.
            stride (int): Stride of the pooling window.
            padding (int): Padding to be applied before pooling.
            dilation (int): Spacing between kernel elements.
        """
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def __call__(self, x):
        """
        Applies Max Pooling 2D to the input tensor.

        Args:
            x: Input tensor of shape (batch_size, channels, height, width).

        Returns:
            Output tensor after Max Pooling 2D, shape (batch_size, channels, pooled_height, pooled_width).
        """
        return max_pool2d(
            x,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )

batch_size = 32
channels = 64
height = 512
width = 512
kernel_size = 4
stride = 1
padding = 1
dilation = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]