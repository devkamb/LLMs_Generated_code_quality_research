import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        self.conv2d = jax.nn.Conv(
            features=in_channels,
            kernel_size=(kernel_size, 1),
            strides=(stride, 1),
            padding=((padding, padding), (0, 0)),
            dilation=(dilation, 1),
            feature_group_count=in_channels,
            use_bias=bias
        )
        
    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv2d(x)

# Test code
batch_size = 64
in_channels = 8
kernel_size = 3
width = 512
height = 512
stride = 1
padding = 0
dilation = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, kernel_size, stride, padding, dilation]