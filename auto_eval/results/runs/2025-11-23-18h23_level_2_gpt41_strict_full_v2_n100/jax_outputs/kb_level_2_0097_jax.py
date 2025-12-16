import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model implementing the pattern "Matmul_AvgPool_GELU_Scale_Max".
    """
    in_features: int
    out_features: int
    pool_kernel_size: int
    scale_factor: float

    @nn.compact
    def __call__(self, x):
        # x: (batch_size, in_features)
        x = nn.Dense(self.out_features)(x)  # (batch_size, out_features)
        # Reshape for 1D pooling: (batch, channels=1, features)
        x = x[:, None, :]  # (batch_size, 1, out_features)
        # AvgPool1d: window_shape=(pool_kernel_size,), strides=(pool_kernel_size,)
        x = nn.avg_pool(
            x,
            window_shape=(1, self.pool_kernel_size),
            strides=(1, self.pool_kernel_size),
            padding='VALID'
        )  # (batch_size, 1, new_features)
        x = jnp.squeeze(x, axis=1)  # (batch_size, new_features)
        x = jax.nn.gelu(x)
        x = x * self.scale_factor
        x = jnp.max(x, axis=1)  # (batch_size,)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
pool_kernel_size = 16
scale_factor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, pool_kernel_size, scale_factor]