import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, *, train: bool = False):
        # First convolutional layer
        x = nn.Conv(features=96, kernel_size=(11, 11), strides=(4, 4), padding='SAME', use_bias=True)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding='VALID')

        # Second convolutional layer
        x = nn.Conv(features=256, kernel_size=(5, 5), strides=(1, 1), padding='SAME', use_bias=True)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding='VALID')

        # Third convolutional layer
        x = nn.Conv(features=384, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=True)(x)
        x = nn.relu(x)

        # Fourth convolutional layer
        x = nn.Conv(features=384, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=True)(x)
        x = nn.relu(x)

        # Fifth convolutional layer
        x = nn.Conv(features=256, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=True)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding='VALID')

        # Flatten
        x = x.reshape((x.shape[0], -1))

        # Fully connected layers
        x = nn.Dense(features=4096)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.0)(x, deterministic=not train)

        x = nn.Dense(features=4096)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.0)(x, deterministic=not train)

        x = nn.Dense(features=self.num_classes)(x)
        return x

# Test code
batch_size = 1024
num_classes = 1000

def get_inputs():
    # JAX expects NHWC by default, but Flax Conv2D supports NCHW if input is NCHW.
    # We'll keep NCHW to match PyTorch.
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, 3, 224, 224), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return [num_classes]