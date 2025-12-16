import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A 3D convolutional layer followed by multiplication, instance normalization, clamping, multiplication, and a max operation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    multiplier_shape: tuple
    clamp_min: float
    clamp_max: float

    @nn.compact
    def __call__(self, x):
        # Conv3D: Flax expects (N, D, H, W, C), PyTorch uses (N, C, D, H, W)
        # So we need to transpose before and after
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (N, D, H, W, C)
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            padding='SAME',
            use_bias=True,
        )(x)
        # multiplier shape: (out_channels, 1, 1, 1)
        # Flax param: (out_channels, 1, 1, 1)
        multiplier = self.param('multiplier', nn.initializers.normal(), self.multiplier_shape)
        # Broadcast multiplier to (1, D, H, W, out_channels)
        multiplier_broadcast = multiplier.reshape((1,) + self.multiplier_shape)
        x = x * multiplier_broadcast
        # InstanceNorm3d: normalize over (D, H, W) for each sample and channel
        # Flax nn.InstanceNorm expects (N, ..., C)
        x = nn.InstanceNorm(axis=(1,2,3), use_scale=True, use_bias=True)(x)
        x = jnp.clip(x, self.clamp_min, self.clamp_max)
        x = x * multiplier_broadcast
        # Max over channel dimension (last axis)
        x = jnp.max(x, axis=-1)
        # Transpose back to (N, D, H, W)
        x = jnp.transpose(x, (0, 1, 2, 3))
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
multiplier_shape = (out_channels, 1, 1, 1)
clamp_min = -1.0
clamp_max = 1.0

def get_inputs():
    # Return a list with a single input array, shape (batch_size, in_channels, depth, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, in_channels, depth, height, width),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max]