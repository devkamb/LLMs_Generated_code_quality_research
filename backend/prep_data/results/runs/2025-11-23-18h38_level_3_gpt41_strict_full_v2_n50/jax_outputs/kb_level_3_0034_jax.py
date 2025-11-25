import jax
import jax.numpy as jnp
from flax import linen as nn

class GRUStack(nn.Module):
    input_size: int
    hidden_size: int
    num_layers: int = 3
    bias: bool = True
    batch_first: bool = False

    @nn.compact
    def __call__(self, x, h0):
        # x: (seq_len, batch_size, input_size) or (batch_size, seq_len, input_size)
        # h0: (num_layers * 2, batch_size, hidden_size)
        num_directions = 2  # bidirectional
        batch_dim = 0 if not self.batch_first else 1

        # Prepare input shape
        if self.batch_first:
            batch_size, seq_len, _ = x.shape
            x = jnp.transpose(x, (1, 0, 2))  # (seq_len, batch_size, input_size)
        else:
            seq_len, batch_size, _ = x.shape

        # Split h0 for each direction and layer
        h0 = h0.reshape(self.num_layers, num_directions, batch_size, self.hidden_size)

        outputs = []
        h_n = []

        for layer in range(self.num_layers):
            layer_outs = []
            for direction in range(num_directions):
                # Each direction has its own GRUCell
                cell = nn.GRUCell(name=f"gru_cell_l{layer}_d{direction}")
                hx = h0[layer, direction]
                if direction == 0:
                    # forward
                    seq = x
                else:
                    # backward
                    seq = jnp.flip(x, axis=0)
                outs = []
                for t in range(seq_len):
                    hx, _ = cell(hx, seq[t])
                    outs.append(hx)
                outs = jnp.stack(outs, axis=0)  # (seq_len, batch_size, hidden_size)
                if direction == 1:
                    outs = jnp.flip(outs, axis=0)
                layer_outs.append(outs)
                h_n.append(hx)
            # Concatenate directions
            x = jnp.concatenate(layer_outs, axis=-1)  # (seq_len, batch_size, hidden_size*2)
            outputs.append(x)
        output = x  # output from last layer
        h_n = jnp.stack(h_n, axis=0)  # (num_layers*2, batch_size, hidden_size)
        if self.batch_first:
            output = jnp.transpose(output, (1, 0, 2))  # (batch_size, seq_len, hidden_size*2)
        return output, h_n

class Model(nn.Module):
    input_size: int
    hidden_size: int
    num_layers: int = 3
    bias: bool = True
    batch_first: bool = False

    @nn.compact
    def __call__(self, x, h0):
        gru = GRUStack(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            bias=self.bias,
            batch_first=self.batch_first,
        )
        output, h_n = gru(x, h0)
        return output

# Test code
batch_size = 10
seq_len = 512
input_size = 128
hidden_size = 256
num_layers = 6

def get_inputs():
    # (seq_len, batch_size, input_size), (num_layers*2, batch_size, hidden_size)
    x = jax.random.uniform(jax.random.PRNGKey(0), (seq_len, batch_size, input_size))
    h0 = jax.random.uniform(jax.random.PRNGKey(1), (num_layers*2, batch_size, hidden_size))
    return [x, h0]

def get_init_inputs():
    return [input_size, hidden_size, num_layers]