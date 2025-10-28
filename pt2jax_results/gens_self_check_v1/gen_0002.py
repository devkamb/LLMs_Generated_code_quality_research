import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        self.conv_transpose = jax.nn.ConvTranspose3D(out_channels, kernel_size, strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)))
        self.bias = jax.random.normal(jax.random.PRNGKey(0), (1, out_channels, 1, 1, 1))  # Broadcastable bias over channels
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
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_channels, depth, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scaling_factor]