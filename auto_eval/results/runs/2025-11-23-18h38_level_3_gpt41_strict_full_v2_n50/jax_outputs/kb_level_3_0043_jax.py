import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_classes: int

    @nn.compact
    def __call__(self, x):
        # First convolutional layer with ReLU activation and max pooling
        x = nn.Conv(features=6, kernel_size=(5, 5), strides=(1, 1), use_bias=True)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding='VALID')

        # Second convolutional layer with ReLU activation and max pooling
        x = nn.Conv(features=16, kernel_size=(5, 5), strides=(1, 1), use_bias=True)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding='VALID')

        # Flatten the output for the fully connected layers
        x = x.reshape((x.shape[0], -1))

        # First fully connected layer with ReLU activation
        x = nn.Dense(features=120)(x)
        x = nn.relu(x)

        # Second fully connected layer with ReLU activation
        x = nn.Dense(features=84)(x)
        x = nn.relu(x)

        # Final fully connected layer
        x = nn.Dense(features=self.num_classes)(x)
        return x

# Test code for the LeNet-5 model (larger batch & image)
batch_size = 4096
num_classes = 20

def get_inputs():
    return [jnp.random.rand(batch_size, 1, 32, 32).astype(jnp.float32)]

def get_init_inputs():
    return [num_classes]