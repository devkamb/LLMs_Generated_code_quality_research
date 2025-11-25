import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, batch normalization, tanh activation, max pooling, and group normalization.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    groups: int
    num_groups: int

    @nn.compact
    def __call__(self, x, train=True):
        # ConvTranspose2d in PyTorch: (N, C_in, H, W) -> (N, C_out, H_out, W_out)
        # Flax ConvTranspose: (N, H, W, C_in) -> (N, H_out, W_out, C_out)
        # So we need to transpose input and output accordingly

        # Move channels to last dimension
        x = jnp.transpose(x, (0, 2, 3, 1))  # (N, H, W, C)

        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            feature_group_count=1,  # PyTorch's groups param is not supported for ConvTranspose2d in Flax
            use_bias=True,
        )(x)

        x = nn.BatchNorm(use_running_average=not train, axis=-1, momentum=0.9, epsilon=1e-5)(x)
        x = jnp.tanh(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding='VALID')
        x = nn.GroupNorm(num_groups=self.num_groups, epsilon=1e-5, axis=-1)(x)

        # Move channels back to (N, C, H, W)
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 512
in_channels  = 64  
out_channels = 128  
height = width = 32
kernel_size  = 5
stride       = 1  
padding      = 1
groups       = 8
num_groups   = 8

def get_inputs():
    # Return a list with a single input array, shape (batch_size, in_channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width), minval=0.0, maxval=1.0)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, num_groups]