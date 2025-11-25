import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Max Pooling 1D.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        """
        Initializes the Max Pooling 1D layer.

        Args:
            kernel_size (int): Size of the window to take a max over.
            stride (int, optional): Stride of the window. Defaults to None (same as kernel_size).
            padding (int, optional): Implicit zero padding to be added on both sides. Defaults to 0.
            dilation (int, optional): Spacing between kernel elements. Defaults to 1.
            return_indices (bool, optional): Whether to return the indices of the maximum values. Defaults to False.
        """
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Max Pooling 1D to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, sequence_length).

        Returns:
            jnp.ndarray: Output tensor with Max Pooling 1D applied, shape (batch_size, num_features, output_sequence_length).
        """
        return maxpool1d(
            x,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            return_indices=self.return_indices
        )

def maxpool1d(x, kernel_size, stride, padding, dilation, return_indices=False):
    """
    MaxPool1d for JAX, emulating PyTorch's behavior.
    Args:
        x: (batch, channels, length)
        kernel_size: int
        stride: int
        padding: int
        dilation: int
        return_indices: bool
    Returns:
        (batch, channels, out_length)
    """
    # x: (N, C, L)
    N, C, L = x.shape
    effective_kernel = dilation * (kernel_size - 1) + 1

    # Pad both sides
    if padding > 0:
        x = jnp.pad(x, ((0,0), (0,0), (padding, padding)), mode='constant', constant_values=-jnp.inf)

    L_padded = x.shape[2]
    out_length = (L_padded - effective_kernel) // stride + 1

    # Get all windowed indices
    idxs = jnp.arange(out_length) * stride
    window_idxs = jnp.arange(kernel_size) * dilation
    idxs = idxs[:, None] + window_idxs[None, :]  # (out_length, kernel_size)
    # idxs: (out_length, kernel_size)

    # Gather windows
    def gather_windows(x1d):
        # x1d: (L_padded,)
        return x1d[idxs]  # (out_length, kernel_size)

    # vmap over batch and channel
    x_windows = jax.vmap(
        lambda x1: jax.vmap(gather_windows)(x1)
    )(x)  # (N, C, out_length, kernel_size)

    # Compute max and optionally indices
    max_vals = jnp.max(x_windows, axis=-1)  # (N, C, out_length)
    if return_indices:
        max_idxs = jnp.argmax(x_windows, axis=-1)  # (N, C, out_length)
        return max_vals, max_idxs
    else:
        return max_vals

batch_size = 64
features = 192
sequence_length = 65536

kernel_size = 8
stride      = 1
padding     = 4
dilation    = 3            

return_indices = False

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, sequence_length))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation, return_indices]