import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, *, train: bool = False):
        # Block 1
        x = nn.Conv(features=64, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=64, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')

        # Block 2
        x = nn.Conv(features=128, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=128, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')

        # Block 3
        x = nn.Conv(features=256, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=256, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=256, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')

        # Block 4
        x = nn.Conv(features=512, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=512, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=512, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')

        # Block 5
        x = nn.Conv(features=512, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=512, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(features=512, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')

        # Flatten
        x = x.reshape((x.shape[0], -1))

        # Classifier
        x = nn.Dense(features=4096)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.0)(x, deterministic=not train)
        x = nn.Dense(features=4096)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.0)(x, deterministic=not train)
        x = nn.Dense(features=self.num_classes)(x)
        return x

# Test code
batch_size = 10
num_classes = 1000

def get_inputs():
    # JAX expects NHWC by default, but Flax Conv2D supports NCHW if input is NCHW.
    # We'll keep NCHW to match PyTorch.
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, 3, 224, 224))
    return [x]

def get_init_inputs():
    return [num_classes]