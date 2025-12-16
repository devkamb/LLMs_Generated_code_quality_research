import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    squeeze_channels: int
    expand1x1_channels: int
    expand3x3_channels: int

    @nn.compact
    def __call__(self, x):
        # x: (batch, in_channels, height, width)
        x = nn.Conv(
            features=self.squeeze_channels,
            kernel_size=(1, 1),
            use_bias=True,
            name='squeeze'
        )(x)
        x = nn.relu(x)

        expand1x1 = nn.Conv(
            features=self.expand1x1_channels,
            kernel_size=(1, 1),
            use_bias=True,
            name='expand1x1'
        )(x)
        expand1x1 = nn.relu(expand1x1)

        expand3x3 = nn.Conv(
            features=self.expand3x3_channels,
            kernel_size=(3, 3),
            padding='SAME',
            use_bias=True,
            name='expand3x3'
        )(x)
        expand3x3 = nn.relu(expand3x3)

        out = jnp.concatenate([expand1x1, expand3x3], axis=1)
        return out

# Test code
batch_size = 128
num_input_features = 3
num_output_features = 64
height, width = 256, 256
squeeze_channels = 6
expand1x1_channels = 64
expand3x3_channels = 64

def get_inputs():
    return [jnp.random.rand(batch_size, num_input_features, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [num_input_features, squeeze_channels, expand1x1_channels, expand3x3_channels]

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(
        in_channels=num_input_features,
        squeeze_channels=squeeze_channels,
        expand1x1_channels=expand1x1_channels,
        expand3x3_channels=expand3x3_channels
    )
    # Get dummy input
    x = get_inputs()[0]
    # Initialize parameters
    variables = model.init(jax.random.PRNGKey(0), x)
    # Forward pass
    y = model.apply(variables, x)
    print("Output shape:", y.shape)
    # Should be (batch_size, expand1x1_channels + expand3x3_channels, height, width)