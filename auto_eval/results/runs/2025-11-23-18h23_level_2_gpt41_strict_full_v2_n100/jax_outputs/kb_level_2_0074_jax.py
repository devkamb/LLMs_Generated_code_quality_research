import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, scales the output, applies batch normalization, 
    and then performs global average pooling. 
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    scale_factor: float
    eps: float = 1e-5
    momentum: float = 0.1

    @nn.compact
    def __call__(self, x, train=True):
        # ConvTranspose3d in PyTorch uses (N, C, D, H, W)
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            padding='SAME',
            use_bias=True,
            dimension_numbers=('NCDHW', 'OIDHW', 'NCDHW')
        )(x)
        x = x * self.scale_factor
        x = nn.BatchNorm(
            use_running_average=not train,
            momentum=self.momentum,
            epsilon=self.eps,
            axis=1,  # channel axis for NCDHW
        )(x)
        # Global average pooling over D, H, W (axes 2, 3, 4)
        x = jnp.mean(x, axis=(2, 3, 4), keepdims=True)
        return x

batch_size = 16
in_channels = 64
out_channels = 128
depth, height, width = 16, 32, 32
kernel_size = 5
scale_factor = 2.0

def get_inputs():
    # Return a list with a single input array, matching PyTorch's shape (N, C, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key, (batch_size, in_channels, depth, height, width), minval=0.0, maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scale_factor]