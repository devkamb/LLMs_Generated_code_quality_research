import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        self.conv_transpose3d = jax.nn.ConvTranspose3D(
            features=out_channels,
            kernel_size=(kernel_size, kernel_size, kernel_size),
            strides=(stride, stride, stride),
            padding=((padding, padding), (padding, padding), (padding, padding)),
            output_padding=(output_padding, output_padding, output_padding),
            dilation=(dilation, dilation, dilation),
            feature_group_count=groups,
            use_bias=bias
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv_transpose3d(x)

# Test code
batch_size = 8
in_channels = 48
out_channels = 24
kernel_size = 3
depth = 96
height = 96
width = 96

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization