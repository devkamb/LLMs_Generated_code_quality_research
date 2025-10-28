import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        # Compute output dimensions
        batch_size, _, depth, width, height = x.shape
        depth_out = (depth + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        width_out = (width + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        height_out = (height + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        # Initialize output tensor
        output = jnp.zeros((batch_size, self.out_channels, depth_out, width_out, height_out))

        # Perform convolution
        for d in range(depth_out):
            for w in range(width_out):
                for h in range(height_out):
                    d_start = d * self.stride - self.padding
                    w_start = w * self.stride - self.padding
                    h_start = h * self.stride - self.padding

                    d_end = d_start + self.kernel_size * self.dilation
                    w_end = w_start + self.kernel_size * self.dilation
                    h_end = h_start + self.kernel_size * self.dilation

                    d_slice = slice(d_start, d_end, self.dilation)
                    w_slice = slice(w_start, w_end, self.dilation)
                    h_slice = slice(h_start, h_end, self.dilation)

                    output[:, :, d, w, h] = jnp.sum(x[:, :, d_slice, w_slice, h_slice], axis=(2, 3, 4))

        if self.bias:
            output += self.bias

        return output

# Test code
batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
depth = 64
width = 64
height = 64

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, depth, width, height))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization