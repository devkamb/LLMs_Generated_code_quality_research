import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_input_features: int
    num_output_features: int

    @nn.compact
    def __call__(self, x):
        # BatchNorm over channel axis (axis=1 for NCHW)
        x = nn.BatchNorm(use_running_average=False, axis=1, momentum=0.1, epsilon=1e-5)(x)
        x = nn.relu(x)
        x = nn.Conv(
            features=self.num_output_features,
            kernel_size=(1, 1),
            strides=(1, 1),
            use_bias=False
        )(x)
        # AvgPool2d with kernel_size=2, stride=2, NCHW
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2), padding='VALID', data_format='NCHW')
        return x

batch_size = 128
num_input_features = 32
num_output_features = 64
height, width = 256, 256

def get_inputs():
    # Return a list with a single input array, shape (batch, channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, num_input_features, height, width),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [num_input_features, num_output_features]