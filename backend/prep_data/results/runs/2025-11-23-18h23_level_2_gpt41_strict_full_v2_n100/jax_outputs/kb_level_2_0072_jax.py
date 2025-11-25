import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a GEMM, Group Normalization, Minimum operation, and Bias addition.
    """
    in_features: int
    out_features: int
    num_groups: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x):
        # GEMM (Linear)
        x = nn.Dense(self.out_features)(x)
        # GroupNorm expects (N, ..., C), so add a dummy spatial dimension to match PyTorch's (N, C, H, W)
        x = x[:, None, :]  # (N, 1, C)
        # Flax GroupNorm expects features as the last dim, so transpose to (N, 1, C)
        x = nn.GroupNorm(num_groups=self.num_groups, epsilon=1e-5, use_bias=True, use_scale=True)(x)
        # Min over the "spatial" dimension (axis=1), keepdim=True
        x = jnp.min(x, axis=1, keepdims=True)  # (N, 1, C)
        # Add bias: bias shape is (1, out_features, 1, 1), need to broadcast to (N, 1, C)
        # We'll define bias as a parameter
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        # Reshape bias to (1, 1, C) to match (N, 1, C)
        bias_reshaped = jnp.reshape(bias, (1, 1, self.out_features))
        x = x + bias_reshaped
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 512
bias_shape = (1, out_features, 1, 1)

def get_inputs():
    # Return a list with a single input array of shape (batch_size, in_features)
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, bias_shape]