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
        :param h0: The initial hidden state for the input sequence, shape (num_layers * num_directions, batch_size, hidden_size)
        :return: h_n
        """
        # Bidirectional GRU: num_directions = 2
        num_directions = 2
        # Flax's nn.GRUCell is unidirectional, so we need to implement bidirectional stacking manually
        def gru_layer(inputs, h, fw_cell, bw_cell):
            # inputs: (seq_len, batch_size, input_size)
            # h: (num_directions, batch_size, hidden_size)
            # Forward
            def fw_scan(carry, x):
                h = fw_cell(carry, x)
                return h, h
            fw_init = h[0]
            fw_outputs, fw_states = jax.lax.scan(fw_scan, fw_init, inputs)
            # Backward
            def bw_scan(carry, x):
                h = bw_cell(carry, x)
                return h, h
            bw_init = h[1]
            bw_inputs = jnp.flip(inputs, axis=0)
            bw_outputs, bw_states = jax.lax.scan(bw_scan, bw_init, bw_inputs)
            bw_outputs = jnp.flip(bw_outputs, axis=0)
            # Concatenate outputs
            outputs = jnp.concatenate([fw_outputs, bw_outputs], axis=-1)
            hn = jnp.stack([fw_outputs[-1], bw_outputs[0]], axis=0)
            return outputs, hn

        # Prepare input
        if self.batch_first:
            # (batch, seq, feat) -> (seq, batch, feat)
            x = jnp.transpose(x, (1, 0, 2))

        seq_len, batch_size, _ = x.shape

        # h0: (num_layers * num_directions, batch_size, hidden_size)
        h0 = h0.reshape((self.num_layers, num_directions, batch_size, self.hidden_size))

        outputs = x
        hn_list = []
        for layer in range(self.num_layers):
            fw_cell = nn.GRUCell(name=f'fw_gru_{layer}', use_bias=self.bias)
            bw_cell = nn.GRUCell(name=f'bw_gru_{layer}', use_bias=self.bias)
            h_layer = h0[layer]  # (2, batch, hidden_size)
            outputs, hn = gru_layer(outputs, h_layer, fw_cell, bw_cell)
            # For next layer, outputs shape: (seq_len, batch_size, hidden_size*2)
            # For next layer, split outputs for each direction
            # We'll split outputs for each direction for the next layer
            # But GRU expects input_size, so we keep outputs as is
            hn_list.append(hn)
        # hn_list: list of (2, batch, hidden_size), len=num_layers
        h_n = jnp.concatenate(hn_list, axis=0)  # (num_layers*2, batch, hidden_size)

        if self.batch_first:
            # outputs: (seq, batch, hidden*2) -> (batch, seq, hidden*2)
            outputs = jnp.transpose(outputs, (1, 0, 2))

        return h_n

# Test code
batch_size = 10
seq_len = 512
input_size = 128
hidden_size = 256
num_layers = 6

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (seq_len, batch_size, input_size))
    h0 = jax.random.uniform(jax.random.PRNGKey(1), (num_layers*2, batch_size, hidden_size))
    return [x, h0]

def get_init_inputs():
    return [input_size, hidden_size, num_layers]