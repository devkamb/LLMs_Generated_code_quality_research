import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size_h = kernel_size_h
        self.kernel_size_w = kernel_size_w
        self.stride_h = stride_h
        self.stride_w = stride_w
        self.padding_h = padding_h
        self.padding_w = padding_w
        self.dilation_h = dilation_h
        self.dilation_w = dilation_w
        self.groups = groups
        self.bias = bias

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, _, height, width = x.shape
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding_h, self.padding_h), (self.padding_w, self.padding_w)))

        out_height = (height + 2 * self.padding_h - self.dilation_h * (self.kernel_size_h - 1) - 1) // self.stride_h + 1
        out_width = (width + 2 * self.padding_w - self.dilation_w * (self.kernel_size_w - 1) - 1) // self.stride_w + 1

        output = jnp.zeros((batch_size, self.out_channels, out_height, out_width))

        for i in range(self.kernel_size_h):
            for j in range(self.kernel_size_w):
                h_start = i * self.dilation_h
                w_start = j * self.dilation_w
                output += x_padded[:, :, h_start:h_start + out_height * self.stride_h:self.stride_h, w_start:w_start + out_width * self.stride_w:self.stride_w]

        if self.bias:
            output += self.bias

        return output

# Test code
batch_size = 32
in_channels = 128
out_channels = 128
kernel_size_h = 3
kernel_size_w = 7
width = 256
height = 128
stride_h = 1
stride_w = 1
padding_h = 0
padding_w = 0
dilation_h = 1
dilation_w = 1
groups = in_channels

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size_h, kernel_size_w, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups]