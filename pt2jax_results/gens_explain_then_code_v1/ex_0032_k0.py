import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    scaling_factor: float

    def setup(self):
        self.conv_transpose = nn.ConvTranspose3D(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding))
        )
        self.bias = self.param('bias', nn.initializers.normal(), (1, self.out_channels, 1, 1, 1))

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