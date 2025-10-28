import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a transposed convolution, batch normalization, tanh activation, max pooling, and group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        self.conv_transpose = jax.nn.ConvTranspose(
            features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((padding, padding), (padding, padding))
        )
        self.batch_norm = jax.nn.BatchNorm(use_running_average=False)
        self.tanh = jax.nn.tanh
        self.max_pool = jax.nn.max_pool
        self.group_norm = jax.nn.GroupNorm(num_groups=num_groups)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.batch_norm(x)
        x = self.tanh(x)
        x = self.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding='VALID')
        x = self.group_norm(x)
        return x

batch_size = 512
in_channels  = 64  
out_channels = 128  
height = width = 2048  
kernel_size  = 5
stride       = 1  
padding      = 1
groups       = 8
num_groups   = 8
height, width = 32, 32

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, num_groups]