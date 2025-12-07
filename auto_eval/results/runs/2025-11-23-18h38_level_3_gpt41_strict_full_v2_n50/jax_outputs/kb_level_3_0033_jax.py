import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    input_size: int
    hidden_size: int
    num_layers: int = 3
    bias: bool = True
    batch_first: bool = False

    @nn.compact
    def __call__(self, x, h0):
        """
        :param x: The input tensor, shape (seq_len, batch_size, input_size) if batch_first=False, otherwise (batch_size, seq_len, input_size)
        :param h0: The initial hidden state for the input sequence, shape (num_layers, batch_size, hidden_size)
        :return: h_n: The hidden state for t = seq_len, shape (num_layers, batch_size, hidden_size)
        """
        # Flax's nn.GRUCell is a cell, not a full GRU layer, so we need to unroll manually
        # We'll implement a multi-layer GRU stack

        def gru_step(carry, x_t):
            h_prev = carry  # (num_layers, batch_size, hidden_size)
            h_next = []
            input_t = x_t
            for layer in range(self.num_layers):
                gru_cell = nn.GRUCell(
                    name=f"gru_cell_{layer}",
                    use_bias=self.bias,
                )
                h, new_state = gru_cell(input_t, h_prev[layer])
                h_next.append(new_state)
                input_t = h  # output of this layer is input to next
            h_next = jnp.stack(h_next, axis=0)
            return h_next, input_t  # carry, y_t

        # Prepare input shape
        if self.batch_first:
            # (batch, seq, feature) -> (seq, batch, feature)
            x = jnp.transpose(x, (1, 0, 2))
        seq_len, batch_size, _ = x.shape

        # h0: (num_layers, batch_size, hidden_size)
        carry = h0

        outputs = []
        for t in range(seq_len):
            carry, y_t = gru_step(carry, x[t])
            outputs.append(y_t)
        outputs = jnp.stack(outputs, axis=0)  # (seq_len, batch_size, hidden_size)

        # For compatibility, output shape should match PyTorch's GRU output
        # output: (seq_len, batch_size, hidden_size)
        # h_n: (num_layers, batch_size, hidden_size)
        if self.batch_first:
            outputs = jnp.transpose(outputs, (1, 0, 2))  # (batch, seq, hidden)

        h_n = carry
        return h_n

# Test code
batch_size = 10
seq_len = 512
input_size = 128
hidden_size = 256
num_layers = 6

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (seq_len, batch_size, input_size))
    h0 = jax.random.uniform(jax.random.PRNGKey(1), (num_layers, batch_size, hidden_size))
    return [x, h0]

def get_init_inputs():
    return [input_size, hidden_size, num_layers]