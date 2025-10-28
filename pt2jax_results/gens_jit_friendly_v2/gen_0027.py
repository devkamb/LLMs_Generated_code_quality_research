import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a GEMM, applies Group Normalization, and then HardTanh.
    """
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        self.gemm_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
        self.group_norm_scale = jnp.ones(out_features)
        self.group_norm_bias = jnp.zeros(out_features)
        self.num_groups = num_groups
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = jnp.dot(x, self.gemm_weights)
        x = self.group_norm(x)
        x = jnp.clip(x, self.hardtanh_min, self.hardtanh_max)
        return x

    def group_norm(self, x):
        N, C = x.shape
        x = x.reshape(N, self.num_groups, C // self.num_groups)
        mean = jnp.mean(x, axis=(1, 2), keepdims=True)
        var = jnp.var(x, axis=(1, 2), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + 1e-5)
        x = x.reshape(N, C)
        return x * self.group_norm_scale + self.group_norm_bias

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 16
hardtanh_min = -2.0
hardtanh_max = 2.0

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(1), (batch_size, in_features))]

def get_init_inputs():
    return [in_features, out_features, num_groups, hardtanh_min, hardtanh_max]