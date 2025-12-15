import jax
import jax.numpy as jnp

class Model:
    def __init__(self, model_name, config):
        self.model_name = model_name
        self.config = config
        # Placeholder: In JAX, you would load or define your model here.
        # For demonstration, we'll use a simple dense layer as a stand-in.
        self.vocab_size = config['vocab_size']
        self.hidden_size = config.get('hidden_size', 768)

    def __call__(self, x):
        # Dummy logits: [batch, seq, vocab_size]
        batch_size, seq_len = x.shape
        logits = jnp.zeros((batch_size, seq_len, self.vocab_size))
        return logits

model_name = "facebook/opt-1.3b"
# Simulate config as a dict for this example
config = {
    'vocab_size': 50272,
    'hidden_size': 2048
}
vocab_size = config['vocab_size']
sequence_length = 32
batch_size = 512

def get_inputs():
    inputs = jax.random.randint(
        jax.random.PRNGKey(0),
        (batch_size, sequence_length),
        minval=0,
        maxval=vocab_size
    )
    return [inputs]

def get_init_inputs():
    return [model_name, config]