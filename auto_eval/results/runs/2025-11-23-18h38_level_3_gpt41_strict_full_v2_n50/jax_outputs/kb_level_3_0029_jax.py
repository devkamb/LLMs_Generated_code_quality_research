import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    input_size: int
    hidden_size: int
    num_layers: int
    output_size: int
    dropout: float = 0.0

    @nn.compact
    def __call__(self, x, h0, c0):
        """
        Forward pass through the LSTM model.

        :param x: The input tensor, shape (batch_size, sequence_length, input_size)
        :param h0: Initial hidden state, shape (num_layers, batch_size, hidden_size)
        :param c0: Initial cell state, shape (num_layers, batch_size, hidden_size)
        :return: The cell state after processing, shape (num_layers, batch_size, hidden_size)
        """
        batch_size, seq_len, _ = x.shape

        def lstm_cell():
            return nn.OptimizedLSTMCell()

        # Stack LSTM layers
        cells = [lstm_cell() for _ in range(self.num_layers)]

        # Prepare initial states
        h = [h0[i] for i in range(self.num_layers)]
        c = [c0[i] for i in range(self.num_layers)]

        def step_fn(carry, x_t):
            h_list, c_list = carry
            new_h_list = []
            new_c_list = []
            input_t = x_t
            for i, cell in enumerate(cells):
                h_i, c_i = h_list[i], c_list[i]
                (new_c_i, new_h_i) = cell((c_i, h_i), input_t)
                input_t = new_h_i
                if self.dropout > 0.0 and i < self.num_layers - 1:
                    input_t = nn.Dropout(rate=self.dropout, deterministic=False)(input_t)
                new_h_list.append(new_h_i)
                new_c_list.append(new_c_i)
            return (new_h_list, new_c_list), input_t

        # Scan over sequence
        (final_h, final_c), outputs = jax.lax.scan(
            step_fn,
            (h, c),
            jnp.swapaxes(x, 0, 1)  # (seq_len, batch, input_size)
        )
        # outputs: (seq_len, batch, hidden_size)
        outputs = jnp.swapaxes(outputs, 0, 1)  # (batch, seq_len, hidden_size)

        # Decode the hidden state of the last time step
        out = outputs[:, -1, :]  # (batch, hidden_size)
        out = nn.Dense(self.output_size)(out)  # (batch, output_size)

        # Return the final cell state (as in the PyTorch code)
        final_c = jnp.stack(final_c, axis=0)  # (num_layers, batch, hidden_size)
        return final_c

# Test code
batch_size = 10
sequence_length = 512
input_size = 128
hidden_size = 256
num_layers = 6
output_size = 10
dropout = 0.0

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, sequence_length, input_size))
    h0 = jax.random.uniform(key, (num_layers, batch_size, hidden_size))
    c0 = jax.random.uniform(key, (num_layers, batch_size, hidden_size))
    return [x, h0, c0]

def get_init_inputs():
    return [input_size, hidden_size, num_layers, output_size, dropout]