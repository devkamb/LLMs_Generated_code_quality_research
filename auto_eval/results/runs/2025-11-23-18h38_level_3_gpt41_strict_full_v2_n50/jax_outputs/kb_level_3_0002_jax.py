import jax
import jax.numpy as jnp
from flax import linen as nn

class VGG19Features(nn.Module):
    @nn.compact
    def __call__(self, x):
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
        x = nn.Conv(features=512, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')
        return x

class VGG19Classifier(nn.Module):
    num_classes: int

    @nn.compact
    def __call__(self, x):
        x = x.reshape((x.shape[0], -1))  # flatten
        x = nn.Dense(features=4096)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.0, deterministic=True)(x)
        x = nn.Dense(features=4096)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.0, deterministic=True)(x)
        x = nn.Dense(features=self.num_classes)(x)
        return x

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, *, train=False):
        # Input x: (batch, 3, 224, 224)
        # Flax expects (batch, H, W, C)
        if x.shape[1] == 3:
            x = jnp.transpose(x, (0,2,3,1))
        x = VGG19Features()(x)
        # x: (batch, 7, 7, 512)
        x = jnp.transpose(x, (0,3,1,2))  # (batch, 512, 7, 7)
        x = x.reshape((x.shape[0], -1))  # flatten
        x = VGG19Classifier(self.num_classes)(x)
        return x

# Test code
batch_size = 10
num_classes = 1000

def get_inputs():
    # Return a list with a single input array of shape (batch_size, 3, 224, 224)
    return [jnp.random.rand(batch_size, 3, 224, 224).astype(jnp.float32)]

def get_init_inputs():
    return [num_classes]