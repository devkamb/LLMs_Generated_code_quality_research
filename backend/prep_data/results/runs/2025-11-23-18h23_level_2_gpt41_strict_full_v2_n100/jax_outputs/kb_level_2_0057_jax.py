import jax
import jax.numpy as jnp
from flax import linen as nn

class GroupNorm3D(nn.Module):
    num_groups: int
    num_channels: int
    eps: float = 1e-5
    use_bias: bool = True
    use_scale: bool = True

    @nn.compact
    def __call__(self, x):
        # x: (batch, channels, D, H, W)
        B, C, D, H, W = x.shape
        assert C == self.num_channels, "Input channels must match num_channels"
        G = self.num_groups
        assert C % G == 0, "num_channels must be divisible by num_groups"
        x = x.reshape(B, G, C // G, D, H, W)
        mean = jnp.mean(x, axis=(2,3,4,5), keepdims=True)
        var = jnp.var(x, axis=(2,3,4,5), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        x = x.reshape(B, C, D, H, W)
        if self.use_scale:
            gamma = self.param('gamma', nn.initializers.ones, (1, C, 1, 1, 1))
            x = x * gamma
        if self.use_bias:
            beta = self.param('beta', nn.initializers.zeros, (1, C, 1, 1, 1))
            x = x + beta
        return x

class ConvTranspose3d(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # x: (batch, in_channels, D, H, W)
        # Flax ConvTranspose expects (batch, D, H, W, in_channels)
        x = jnp.transpose(x, (0,2,3,4,1))
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1,1,1),
            padding='SAME',
            use_bias=self.bias,
            feature_group_count=1,
            dtype=x.dtype,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
        )
        x = conv(x)
        # Back to (batch, out_channels, D, H, W)
        x = jnp.transpose(x, (0,4,1,2,3))
        return x

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    groups: int
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        x = ConvTranspose3d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            bias=self.bias
        )(x)
        x = nn.relu(x)
        x = GroupNorm3D(
            num_groups=self.groups,
            num_channels=self.out_channels
        )(x)
        return x

batch_size = 16
in_channels = 64
out_channels = 128
D, H, W = 32, 32, 32
kernel_size = 3
groups = 8
bias = False

def get_inputs():
    # Return a list with a single input array of shape (batch, in_channels, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, D, H, W))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, groups, bias]