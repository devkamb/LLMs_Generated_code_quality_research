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
        :return: The output hidden state, shape (num_layers, batch_size, hidden_size)
        """
        batch_size, seq_len, _ = x.shape

        # Flax's LSTMCell is single-layer, so we stack them manually
        class StackedLSTM(nn.Module):
            hidden_size: int
            num_layers: int
            dropout: float

            @nn.compact
            def __call__(self, x, h0, c0, train=False):
                outputs = []
                h_n = []
                c_n = []
                seq_len = x.shape[1]
                input_ = x
                for layer in range(self.num_layers):
                    lstm_cell = nn.scan(
                        nn.LSTMCell,
                        variable_broadcast="params",
                        split_rngs={"params": False},
                        in_axes=1,
                        out_axes=1,
                        name=f"lstm_layer_{layer}"
                    )(name=f"cell_{layer}", features=self.hidden_size)
                    h, c = h0[layer], c0[layer]
                    out, (h_last, c_last) = lstm_cell(input_, (h, c))
                    if self.dropout > 0.0 and layer < self.num_layers - 1:
                        out = nn.Dropout(rate=self.dropout, deterministic=not train)(out)
                    input_ = out
                    h_n.append(h_last)
                    c_n.append(c_last)
                return input_, (jnp.stack(h_n, axis=0), jnp.stack(c_n, axis=0))

        lstm = StackedLSTM(self.hidden_size, self.num_layers, self.dropout)
        out, (hn, cn) = lstm(x, h0, c0, train=False)
        # out: (batch, seq, hidden)
        out_last = out[:, -1, :]  # (batch, hidden)
        fc = nn.Dense(self.output_size)
        out_fc = fc(out_last)  # (batch, output_size)
        return hn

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