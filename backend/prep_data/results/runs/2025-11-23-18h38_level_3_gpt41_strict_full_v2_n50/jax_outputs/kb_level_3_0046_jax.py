import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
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
        branch1x1 = nn.Conv(self.out_1x1, kernel_size=(1, 1))(x)

        # 3x3 convolution branch
        branch3x3 = nn.Conv(self.reduce_3x3, kernel_size=(1, 1))(x)
        branch3x3 = nn.Conv(self.out_3x3, kernel_size=(3, 3), padding='SAME')(branch3x3)

        # 5x5 convolution branch
        branch5x5 = nn.Conv(self.reduce_5x5, kernel_size=(1, 1))(x)
        branch5x5 = nn.Conv(self.out_5x5, kernel_size=(5, 5), padding='SAME')(branch5x5)

        # Max pooling branch
        branch_pool = nn.max_pool(x, window_shape=(3, 3), strides=(1, 1), padding='SAME')
        branch_pool = nn.Conv(self.pool_proj, kernel_size=(1, 1))(branch_pool)

        # Concatenate along the channel axis (axis=1 for NCHW)
        outputs = [branch1x1, branch3x3, branch5x5, branch_pool]
        return jnp.concatenate(outputs, axis=1)

# Test code
in_channels = 480
out_1x1 = 192
reduce_3x3 = 96
out_3x3 = 208
reduce_5x5 = 16
out_5x5 = 48
pool_proj = 64
batch_size = 10
height = 224
width = 224

def get_inputs():
    # JAX/Flax expects NCHW by default for Conv, so we keep the shape
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj]

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(*get_init_inputs())
    # Initialize parameters
    rng = jax.random.PRNGKey(0)
    x = get_inputs()[0]
    variables = model.init(rng, x)
    # Forward pass
    y = model.apply(variables, x)
    print("Output shape:", y.shape)