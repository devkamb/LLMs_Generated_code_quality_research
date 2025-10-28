import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a series of operations:
    1. Transposed 3D convolution
    2. Mean pooling (across depth)
    3. Addition
    4. Softmax (across channels)
    5. Tanh activation
    6. Scaling
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        self.conv_transpose = jax.nn.ConvTranspose3D(in_channels, out_channels, kernel_size, strides=stride, padding=padding)
        self.bias = jnp.random.randn(1, out_channels, 1, 1, 1)  # Broadcastable bias over channels
        self.scaling_factor = scaling_factor

    def __call__(self, x):
        x = self.conv_transpose(x)                            # (B, C, D, H, W)
        x = jnp.mean(x, axis=2, keepdims=True)               # Mean pool over depth dim (D)
        x = x + self.bias                                     # Bias add per channel
        x = jax.nn.softmax(x, axis=1)                        # Softmax over channels
        x = jax.nn.tanh(x)                                   # Nonlinearity
        x = x * self.scaling_factor                           # Scaling
        return x

# === Test config ===
batch_size = 16
in_channels  = 16  
out_channels = 64  
depth = 32; height = width = 128  
kernel_size  = 3
stride       = 1  
padding = 1
scaling_factor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scaling_factor]