import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Max Pooling 3D.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        """
        Initializes the Max Pooling 3D layer.

        Args:
            kernel_size (int): Size of the kernel for the max pooling operation.
            stride (int, optional): Stride of the pooling operation. Defaults to None, which means stride is equal to kernel_size.
            padding (int, optional): Padding applied to the input tensor. Defaults to 0.
            dilation (int, optional): Spacing between kernel elements. Defaults to 1.
            return_indices (bool, optional): Whether to return indices of the maximum values. Defaults to False.
            ceil_mode (bool, optional): When True, the output size is ceil(input_size / stride) instead of floor. Defaults to False.
        """
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.ceil_mode = ceil_mode

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Max Pooling 3D to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, channels, dim1, dim2, dim3).

        Returns:
            jnp.ndarray: Output tensor with Max Pooling 3D applied.
        """
        # x: (N, C, D, H, W)
        N, C, D, H, W = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        d = self.dilation

        # Calculate effective kernel size with dilation
        eff_k = d * (k - 1) + 1

        # Pad input
        pad = [(0,0), (0,0)]
        for dim in [D, H, W]:
            pad.append((p, p))
        x_padded = jnp.pad(x, pad, mode='constant', constant_values=-jnp.inf)

        # Compute output shape
        def get_out_size(in_size):
            if self.ceil_mode:
                return int(jnp.ceil((in_size + 2 * p - eff_k) / s)) + 1
            else:
                return int(jnp.floor((in_size + 2 * p - eff_k) / s)) + 1

        out_D = get_out_size(D)
        out_H = get_out_size(H)
        out_W = get_out_size(W)

        # Stride tricks for 3D pooling with dilation
        # We want to extract sliding windows of shape (k, k, k) with stride s and dilation d
        # We'll use jax.lax.reduce_window

        window_shape = (1, 1, eff_k, eff_k, eff_k)
        strides = (1, 1, s, s, s)
        # jax.lax.reduce_window does not support dilation directly, so we need to use window_dilation
        window_dimensions = (1, 1, k, k, k)
        window_strides = (1, 1, s, s, s)
        base_dilation = (1, 1, 1, 1, 1)
        window_dilation = (1, 1, d, d, d)

        out = jax.lax.reduce_window(
            x_padded,
            -jnp.inf,
            jax.lax.max,
            window_dimensions,
            window_strides,
            'VALID',
            base_dilation=base_dilation,
            window_dilation=window_dilation
        )

        # Crop to output shape in case of over-padding due to ceil_mode
        out = out[:, :, :out_D, :out_H, :out_W]

        if self.return_indices:
            # Not supported in JAX, so just return the output
            return out, None
        return out

batch_size = 16
channels = 32
dim1 = 128
dim2 = 128
dim3 = 128
kernel_size = 3
stride = 2
padding = 1
dilation = 3

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, dim1, dim2, dim3))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]