import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    groups: int = 1
    bias: bool = False

    def setup(self):
        self.conv3d = nn.Conv3D(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding='SAME' if self.padding == 0 else 'VALID',
            dilation=(self.dilation, self.dilation, self.dilation),
            feature_group_count=self.groups,
            use_bias=self.bias
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv3d(x)

batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
depth = 64
width = 64
height = 64

def get_inputs():
    x = jnp.random.rand(batch_size, depth, height, width, in_channels).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]