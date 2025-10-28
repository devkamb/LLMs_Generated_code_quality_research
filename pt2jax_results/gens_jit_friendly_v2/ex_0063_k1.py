import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        x = jax.nn.ConvTranspose(
            x,
            self.out_channels,
            self.kernel_size,
            strides=(self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding)),
            output_padding=(self.output_padding, self.output_padding)
        )
        x = jax.nn.mish(x)  # Mish activation
        x = x + self.add_value
        x = jax.nn.hardtanh(x, min_val=-1, max_val=1)  # Hardtanh activation
        x = x * self.scale  # Scaling
        return x

batch_size = 128
in_channels = 64  
out_channels = 64  
height = width = 128  
kernel_size = 3
stride = 2  
padding = 1
output_padding = 1
add_value = 0.5
scale = 2

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale]