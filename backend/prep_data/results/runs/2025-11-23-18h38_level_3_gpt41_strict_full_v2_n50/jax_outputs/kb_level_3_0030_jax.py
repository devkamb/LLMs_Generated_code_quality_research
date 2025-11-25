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
        :param h0: Initial hidden state, shape (num_layers*2, batch_size, hidden_size)
        :param c0: Initial cell state, shape (num_layers*2, batch_size, hidden_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        batch_size, seq_len, _ = x.shape
        num_directions = 2  # bidirectional

        # Flax's LSTMCell is unidirectional; we implement multi-layer, bidirectional LSTM manually
        def lstm_layer(inputs, carry, cell_fw, cell_bw, dropout_rate, train):
            # Forward direction
            def scan_fw(carry, x):
                carry, y = cell_fw(carry, x)
                if dropout_rate > 0.0 and train:
                    y = nn.Dropout(rate=dropout_rate)(y, deterministic=not train)
                return carry, y
            _, ys_fw = nn.scan(scan_fw, variable_broadcast="params", split_rngs={"params": False, "dropout": True}, in_axes=1, out_axes=1, length=seq_len)(carry[0], inputs)
            # Backward direction
            def scan_bw(carry, x):
                carry, y = cell_bw(carry, x)
                if dropout_rate > 0.0 and train:
                    y = nn.Dropout(rate=dropout_rate)(y, deterministic=not train)
                return carry, y
            _, ys_bw = nn.scan(scan_bw, variable_broadcast="params", split_rngs={"params": False, "dropout": True}, in_axes=1, out_axes=1, length=seq_len)(carry[1], jnp.flip(inputs, axis=1))
            ys_bw = jnp.flip(ys_bw, axis=1)
            # Concatenate outputs
            ys = jnp.concatenate([ys_fw, ys_bw], axis=-1)
            return ys, (carry[0], carry[1])

        # Prepare initial states for all layers and directions
        h = h0
        c = c0
        out = x
        for layer in range(self.num_layers):
            # Each layer has forward and backward LSTMCell
            cell_fw = nn.LSTMCell(name=f"lstm_fw_{layer}", hidden_size=self.hidden_size)
            cell_bw = nn.LSTMCell(name=f"lstm_bw_{layer}", hidden_size=self.hidden_size)
            # Get initial state for this layer and direction
            h_fw = (h[layer * num_directions + 0], c[layer * num_directions + 0])
            h_bw = (h[layer * num_directions + 1], c[layer * num_directions + 1])
            # Dropout only on all but last layer
            dropout_rate = self.dropout if (layer < self.num_layers - 1) else 0.0
            out, (h_fw_last, h_bw_last) = lstm_layer(out, (h_fw, h_bw), cell_fw, cell_bw, dropout_rate, self.is_mutable_collection('dropout'))
            # For next layer, out is (batch, seq, hidden*2)
        # out: (batch, seq, hidden*2)
        # Take last time step
        out_last = out[:, -1, :]
        out = nn.Dense(self.output_size)(out_last)
        return out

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
    h0 = jax.random.uniform(key, (num_layers*2, batch_size, hidden_size))
    c0 = jax.random.uniform(key, (num_layers*2, batch_size, hidden_size))
    return [x, h0, c0]

def get_init_inputs():
    return [input_size, hidden_size, num_layers, output_size, dropout]