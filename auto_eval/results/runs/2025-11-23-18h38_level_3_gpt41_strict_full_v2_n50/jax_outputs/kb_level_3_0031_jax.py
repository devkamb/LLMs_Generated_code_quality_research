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
        :return: output, h_n
            - output: The output features (h_t) from the last layer of the GRU, for each t, shape (seq_len, batch_size, hidden_size) if batch_first=False, otherwise (batch_size, seq_len, hidden_size)
            - h_n: The hidden state for t = seq_len, shape (num_layers, batch_size, hidden_size)
        """
        # If batch_first, swap axes to (seq_len, batch_size, input_size)
        if self.batch_first:
            x = jnp.swapaxes(x, 0, 1)  # (seq_len, batch_size, input_size)

        batch_size = x.shape[1]
        seq_len = x.shape[0]

        # Define GRUCells for each layer
        cells = [nn.GRUCell(name=f"gru_cell_{i}", hidden_size=self.hidden_size, use_bias=self.bias) for i in range(self.num_layers)]

        def step_fn(carry, x_t):
            h_prev = carry  # (num_layers, batch_size, hidden_size)
            h_next = []
            input_t = x_t
            for i, cell in enumerate(cells):
                h_i, _ = cell(h_prev[i], input_t)
                h_next.append(h_i)
                input_t = h_i
            h_next = jnp.stack(h_next, axis=0)
            return h_next, input_t  # carry, output

        # Scan over sequence
        h_init = h0
        outputs, final_h = jax.lax.scan(step_fn, h_init, x)
        # outputs: (seq_len, batch_size, hidden_size)
        # final_h: (num_layers, batch_size, hidden_size)

        if self.batch_first:
            outputs = jnp.swapaxes(outputs, 0, 1)  # (batch_size, seq_len, hidden_size)

        return outputs, final_h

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