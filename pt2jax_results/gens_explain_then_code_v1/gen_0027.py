import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a GEMM, applies Group Normalization, and then HardTanh.
    """
    in_features: int
    out_features: int
    num_groups: int
    hardtanh_min: float
    hardtanh_max: float

    def setup(self):
        self.gemm = nn.Dense(self.out_features)
        self.group_norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.out_features)
        self.hardtanh = nn.Hardtanh(min_val=self.hardtanh_min, max_val=self.hardtanh_max)

    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = self.gemm(x)
        x = self.group_norm(x)
        x = self.hardtanh(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 16
hardtanh_min = -2.0
hardtanh_max = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, hardtanh_min, hardtanh_max]