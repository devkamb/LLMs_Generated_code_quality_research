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
        return self.depthwise_conv2d(x)

    def depthwise_conv2d(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.lax.conv_general_dilated(
            x,
            jnp.ones((self.kernel_size_h, self.kernel_size_w, 1, 1)),  # Depthwise kernel
            (self.stride_h, self.stride_w),
            padding=((self.padding_h, self.padding_h), (self.padding_w, self.padding_w)),
            dilation=(self.dilation_h, self.dilation_w),
            feature_group_count=self.groups,
            dimension_numbers=('NCHW', 'HWC', 'NCHW')
        )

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