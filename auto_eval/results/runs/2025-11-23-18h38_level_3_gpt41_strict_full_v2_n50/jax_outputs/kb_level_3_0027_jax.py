import jax
import jax.numpy as jnp
from flax import linen as nn

class LSTMCell(nn.Module):
    hidden_size: int

    @nn.compact
    def __call__(self, carry, x):
        h, c = carry
        input_size = x.shape[-1]
        # Concatenate input and hidden state
        concat = jnp.concatenate([x, h], axis=-1)
        # Linear for all gates at once
        gates = nn.Dense(4 * self.hidden_size)(concat)
        i, f, g, o = jnp.split(gates, 4, axis=-1)
        i = jax.nn.sigmoid(i)
        f = jax.nn.sigmoid(f)
        o = jax.nn.sigmoid(o)
        g = jnp.tanh(g)
        new_c = f * c + i * g
        new_h = o * jnp.tanh(new_c)
        return (new_h, new_c), new_h

class LSTMStack(nn.Module):
    input_size: int
    hidden_size: int
    num_layers: int
    dropout: float = 0.0

    @nn.compact
    def __call__(self, x, h0=None, c0=None, train: bool = False):
        # x: (batch, seq, input_size)
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        hs = []
        cs = []
        outs = x
        new_hs = []
        new_cs = []
        for layer in range(self.num_layers):
            cell = LSTMCell(self.hidden_size)
            # Initial hidden/cell state
            if h0 is not None:
                h = h0[layer]
            else:
                h = jnp.zeros((batch_size, self.hidden_size), dtype=outs.dtype)
            if c0 is not None:
                c = c0[layer]
            else:
                c = jnp.zeros((batch_size, self.hidden_size), dtype=outs.dtype)
            carry = (h, c)
            # Scan over sequence
            carry, y = nn.scan(
                cell,
                variable_broadcast="params",
                split_rngs={"params": False},
                in_axes=1,
                out_axes=1,
                name=f"lstm_layer_{layer}"
            )(carry, outs)
            outs = y
            if self.dropout > 0.0 and layer < self.num_layers - 1:
                outs = nn.Dropout(rate=self.dropout, deterministic=not train)(outs)
            new_hs.append(carry[0])
            new_cs.append(carry[1])
        # outs: (batch, seq, hidden_size)
        h_n = jnp.stack(new_hs, axis=0)  # (num_layers, batch, hidden_size)
        c_n = jnp.stack(new_cs, axis=0)  # (num_layers, batch, hidden_size)
        return outs, (h_n, c_n)

class Model(nn.Module):
    input_size: int
    hidden_size: int
    num_layers: int
    output_size: int
    dropout: float = 0.0

    @nn.compact
    def __call__(self, x, h0=None, c0=None, train: bool = False):
        # x: (batch, seq, input_size)
        lstm = LSTMStack(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        )
        out, (h_n, c_n) = lstm(x, h0, c0, train=train)
        # Take last time step
        out_last = out[:, -1, :]  # (batch, hidden_size)
        out_proj = nn.Dense(self.output_size)(out_last)
        return out_proj

# === Test configuration ===
batch_size = 10
sequence_length = 512
input_size = 128
hidden_size = 256
num_layers = 6
output_size = 10
dropout = 0.0

def get_inputs():
    return [jnp.random.rand(batch_size, sequence_length, input_size).astype(jnp.float32)]

def get_init_inputs():
    return [input_size, hidden_size, num_layers, output_size, dropout]