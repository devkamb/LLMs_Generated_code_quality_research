import jax
import jax.numpy as jnp
from flax import linen as nn

batch_size = 256
input_size = 16384
hidden_size = 16384
output_size = 8192
sequence_length = 256

class Model(nn.Module):
    input_size: int
    hidden_size: int
    output_size: int

    @nn.compact
    def __call__(self, x, initial_hidden=None):
        """
        Forward pass of the Vanilla RNN.

        :param x: Input tensor of shape (batch_size, input_size).
        :param initial_hidden: Hidden state tensor of shape (batch_size, hidden_size).
        :return: Output tensor of shape (batch_size, output_size), and the new hidden state.
        """
        # If initial_hidden is not provided, initialize with zeros
        if initial_hidden is None:
            hidden = jnp.zeros((x.shape[0], self.hidden_size), dtype=x.dtype)
        else:
            hidden = initial_hidden

        # Concatenate input and hidden state
        combined = jnp.concatenate([x, hidden], axis=1)
        # Input to hidden
        i2h = nn.Dense(self.hidden_size, name="i2h")
        # Hidden to output
        h2o = nn.Dense(self.output_size, name="h2o")
        # Activation
        tanh = nn.tanh

        new_hidden = tanh(i2h(combined))
        output = h2o(new_hidden)
        return output, new_hidden

def get_inputs():
    # Returns a list: [input, initial_hidden]
    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.uniform(key1, (batch_size, input_size))
    h = jax.random.uniform(key2, (batch_size, hidden_size))
    return [x, h]

def get_init_inputs():
    return [input_size, hidden_size, output_size]

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(input_size=input_size, hidden_size=hidden_size, output_size=output_size)
    # Get dummy inputs
    x, h = get_inputs()
    # Initialize parameters
    variables = model.init(jax.random.PRNGKey(42), x, h)
    # Forward pass
    output, new_hidden = model.apply(variables, x, h)
    print("Output shape:", output.shape)
    print("New hidden shape:", new_hidden.shape)