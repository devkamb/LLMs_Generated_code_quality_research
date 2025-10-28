import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = x + add_input
        x = x * self.hardswish(x)
        return x

    def conv_transpose(self, x):
        # Implementing a 3D transposed convolution using JAX
        return jax.nn.conv_transpose(x, self.kernel_size, strides=(self.stride, self.stride, self.stride),
                                      padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding)),
                                      output_padding=(self.output_padding, self.output_padding))

    @staticmethod
    def hardswish(x):
        return x * jnp.clip((x + 3) / 6, 0, 1)

batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_channels, D, H, W)),
            jax.random.normal(jax.random.PRNGKey(1), (batch_size, out_channels, D * stride, H * stride, W * stride))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]