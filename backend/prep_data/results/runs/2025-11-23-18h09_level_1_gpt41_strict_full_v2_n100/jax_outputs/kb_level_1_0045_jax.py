import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=96,
            kernel_size=(11, 11),
            strides=(4, 4),
            padding='SAME',
            use_bias=True,
        )(x)
        return x

# Test code
batch_size = 256
num_classes = 1000

def get_inputs():
    # JAX/Flax expects NHWC by default, but we use NCHW to match PyTorch, so we transpose
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, 3, 224, 224))
    # Flax Conv expects NHWC, so convert
    x = jnp.transpose(x, (0, 2, 3, 1))
    return [x]

def get_init_inputs():
    return [num_classes]