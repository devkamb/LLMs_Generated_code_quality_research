import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a series of operations: Gemm, Subtract, GlobalAvgPool, LogSumExp, GELU, and ResidualAdd.
    """
    in_features: int
    out_features: int
    bias: bool = True

    def setup(self):
        self.gemm = nn.Dense(self.out_features, use_bias=self.bias)
        self.subtract = self.param('subtract', jax.nn.initializers.normal(), (self.out_features,))

    def __call__(self, x):
        original_x = jnp.array(x)  # clone/detach equivalent

        # Gemm
        x = self.gemm(x)

        # Subtract
        x = x - self.subtract

        # GlobalAvgPool (mean over dim=1, keepdim=True)
        x = jnp.mean(x, axis=1, keepdims=True)

        # LogSumExp (over dim=1, keepdim=True)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)

        # GELU
        x = jax.nn.gelu(x)

        # ResidualAdd
        # original_x shape: (batch_size, in_features)
        # x shape: (batch_size, 1, out_features) after above ops
        # But after mean and logsumexp, x is (batch_size, 1, out_features) only if keepdims=True and axis=1 on 3D input.
        # In this code, after gemm, x is (batch_size, out_features)
        # After mean over axis=1, x is (batch_size, 1)
        # After logsumexp over axis=1, x is (batch_size, 1)
        # After gelu, x is (batch_size, 1)
        # original_x is (batch_size, in_features)
        # To add, we need to broadcast or slice accordingly.
        # We'll broadcast x to match original_x shape if possible.
        x = x + original_x

        return x

batch_size = 2048
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features]