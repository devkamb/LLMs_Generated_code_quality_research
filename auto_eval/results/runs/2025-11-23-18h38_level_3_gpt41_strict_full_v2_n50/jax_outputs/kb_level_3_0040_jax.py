import math
import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    cluster_size: int
    feature_size: int
    ghost_clusters: int

    @nn.compact
    def __call__(self, x, mask=None, train=True):
        # x: (B, N, D)
        batch_size, max_sample, _ = x.shape
        clusters = self.cluster_size + self.ghost_clusters
        init_sc = 1.0 / math.sqrt(self.feature_size)

        # Parameters
        clusters_param = self.param(
            "clusters",
            nn.initializers.normal(stddev=1.0),
            (self.feature_size, clusters)
        ) * init_sc

        clusters2_param = self.param(
            "clusters2",
            nn.initializers.normal(stddev=1.0),
            (1, self.feature_size, self.cluster_size)
        ) * init_sc

        # BatchNorm1d over last dim (clusters)
        batch_norm = nn.BatchNorm(use_running_average=not train, axis=-1, momentum=0.9, epsilon=1e-5, use_bias=True, use_scale=True, name="batch_norm")

        # Flatten x: (B, N, D) -> (B*N, D)
        x_flat = x.reshape(-1, self.feature_size)

        # Assignment: (B*N, D) x (D, K+G) -> (B*N, K+G)
        assignment = jnp.matmul(x_flat, clusters_param)
        assignment = batch_norm(assignment)
        assignment = jax.nn.softmax(assignment, axis=1)
        # Remove ghost assignments
        assignment = assignment[:, :self.cluster_size]
        # (B*N, K) -> (B, N, K)
        assignment = assignment.reshape(batch_size, max_sample, self.cluster_size)
        a_sum = jnp.sum(assignment, axis=1, keepdims=True)  # (B, 1, K)
        a = a_sum * clusters2_param  # (B, 1, K) * (1, D, K) -> (B, D, K)

        # assignment: (B, N, K) -> (B, K, N)
        assignment_t = jnp.transpose(assignment, (0, 2, 1))
        # x: (B*N, D) -> (B, N, D)
        x_reshaped = x_flat.reshape(batch_size, max_sample, self.feature_size)
        # vlad: (B, K, N) x (B, N, D) -> (B, K, D)
        vlad = jnp.matmul(assignment_t, x_reshaped)  # (B, K, D)
        vlad = jnp.transpose(vlad, (0, 2, 1))  # (B, D, K)
        vlad = vlad - a  # (B, D, K)

        # L2 intra norm over D (axis=1)
        vlad = vlad / (jnp.linalg.norm(vlad, axis=1, keepdims=True) + 1e-12)

        # flatten + L2 norm
        vlad = vlad.reshape(batch_size, self.cluster_size * self.feature_size)
        vlad = vlad / (jnp.linalg.norm(vlad, axis=1, keepdims=True) + 1e-12)
        return vlad  # (B, DK)

batch_size = 2048
num_features = 100
num_clusters = 32
feature_size = 512
ghost_clusters = 0

def get_inputs():
    return [jnp.random.rand(batch_size, num_features, feature_size).astype(jnp.float32)]

def get_init_inputs():
    return [num_clusters, feature_size, ghost_clusters]

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(cluster_size=num_clusters, feature_size=feature_size, ghost_clusters=ghost_clusters)
    rng = jax.random.PRNGKey(0)
    x = get_inputs()[0]
    variables = model.init(rng, x, train=True)
    out = model.apply(variables, x, train=True)
    print(out.shape)  # Should be (batch_size, num_clusters * feature_size)