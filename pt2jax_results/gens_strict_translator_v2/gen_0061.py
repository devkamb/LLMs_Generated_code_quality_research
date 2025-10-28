import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        self.conv1d_transpose = jax.nn.ConvTranspose(
            features=out_channels,
            kernel_size=kernel_size,
            strides=stride,
            padding=padding,
            output_padding=output_padding,
            feature_group_count=groups,
            use_bias=bias
        )

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv1d_transpose(x)

# Test code
batch_size = 64
in_channels = 128
out_channels = 128
kernel_size = 3
length = 65536

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization