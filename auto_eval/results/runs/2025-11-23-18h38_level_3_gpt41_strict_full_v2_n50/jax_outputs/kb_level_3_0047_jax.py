import jax
import jax.numpy as jnp
from flax import linen as nn

class InceptionModule(nn.Module):
    in_channels: int
    out_1x1: int
    reduce_3x3: int
    out_3x3: int
    reduce_5x5: int
    out_5x5: int
    pool_proj: int

    @nn.compact
    def __call__(self, x):
        # 1x1 convolution branch
        branch1x1 = nn.Conv(self.out_1x1, kernel_size=(1,1))(x)

        # 3x3 convolution branch
        branch3x3 = nn.Conv(self.reduce_3x3, kernel_size=(1,1))(x)
        branch3x3 = nn.Conv(self.out_3x3, kernel_size=(3,3), padding='SAME')(branch3x3)

        # 5x5 convolution branch
        branch5x5 = nn.Conv(self.reduce_5x5, kernel_size=(1,1))(x)
        branch5x5 = nn.Conv(self.out_5x5, kernel_size=(5,5), padding='SAME')(branch5x5)

        # Max pooling branch
        branch_pool = nn.max_pool(x, window_shape=(3,3), strides=(1,1), padding='SAME')
        branch_pool = nn.Conv(self.pool_proj, kernel_size=(1,1))(branch_pool)

        outputs = [branch1x1, branch3x3, branch5x5, branch_pool]
        return jnp.concatenate(outputs, axis=1)

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, train: bool = False):
        x = nn.Conv(64, kernel_size=(7,7), strides=(2,2), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')

        x = nn.Conv(64, kernel_size=(1,1))(x)
        x = nn.relu(x)
        x = nn.Conv(192, kernel_size=(3,3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')

        x = InceptionModule(192, 64, 96, 128, 16, 32, 32)(x)
        x = InceptionModule(256, 128, 128, 192, 32, 96, 64)(x)
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')

        x = InceptionModule(480, 192, 96, 208, 16, 48, 64)(x)
        x = InceptionModule(512, 160, 112, 224, 24, 64, 64)(x)
        x = InceptionModule(512, 128, 128, 256, 24, 64, 64)(x)
        x = InceptionModule(512, 112, 144, 288, 32, 64, 64)(x)
        x = InceptionModule(528, 256, 160, 320, 32, 128, 128)(x)
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')

        x = InceptionModule(832, 256, 160, 320, 32, 128, 128)(x)
        x = InceptionModule(832, 384, 192, 384, 48, 128, 128)(x)

        # AdaptiveAvgPool2d((1,1)) equivalent: mean over H,W
        x = jnp.mean(x, axis=(2,3), keepdims=True)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dropout(0.0)(x, deterministic=not train)
        x = nn.Dense(self.num_classes)(x)
        return x

# Test code
batch_size = 10
input_channels = 3
height = 224
width = 224
num_classes = 1000

def get_inputs():
    # JAX expects NHWC by default, but Flax Conv uses NCHW if axis=1 (default)
    # So we keep NCHW for compatibility with the above model
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, input_channels, height, width))
    return [x]

def get_init_inputs():
    return [num_classes]