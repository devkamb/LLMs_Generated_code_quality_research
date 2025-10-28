import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_classes: int = 1000

    def setup(self):
        self.conv1 = nn.Conv(features=96, kernel_size=(11, 11), strides=(4, 4), padding=((2, 2), (2, 2)))

    def __call__(self, x):
        x = self.conv1(x)
        return x

# Test code
batch_size = 256
num_classes = 1000

def get_inputs():
    return [jnp.random.rand(batch_size, 3, 224, 224)]

def get_init_inputs():
    return [num_classes]