import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a convolution, subtracts a value, applies HardSwish, MaxPool, and Mish activation functions.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    subtract_value: float
    pool_kernel_size: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=True
        )(x)
        x = x - self.subtract_value
        x = hard_swish(x)
        x = nn.max_pool(
            x,
            window_shape=(self.pool_kernel_size, self.pool_kernel_size),
            strides=(self.pool_kernel_size, self.pool_kernel_size),
            padding='VALID'
        )
        x = mish(x)
        return x

def hard_swish(x):
    return x * jnp.clip(x + 3, 0, 6) / 6

def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))

batch_size = 128
in_channels = 64
out_channels = 128
height = width = 128
kernel_size = 3
subtract_value = 0.5
pool_kernel_size = 2

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size]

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
    print(y.shape)