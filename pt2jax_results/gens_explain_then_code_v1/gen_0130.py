import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_features: int
    out_features: int
    bias: bool = True

    def setup(self):
        self.gemm = nn.Dense(self.out_features, use_bias=self.bias)
        self.subtract = self.param('subtract', nn.initializers.normal(), (self.out_features,))

    def __call__(self, x):
        original_x = x

        # Gemm
        x = self.gemm(x)

        # Subtract
        x = x - self.subtract

        # GlobalAvgPool
        x = jnp.mean(x, axis=1, keepdims=True)

        # LogSumExp
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)

        # GELU
        x = jax.nn.gelu(x)

        # ResidualAdd
        x = x + original_x

        return x

batch_size = 2048
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]