import jax
import jax.numpy as jnp

# Placeholder for a causal language model.
# In practice, you would use a Flax model or implement your own.
class DummyCausalLM:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def __call__(self, x):
        # Simulate logits output: (batch, seq_len, vocab_size)
        batch_size, seq_len = x.shape
        # For demonstration, return zeros
        logits = jnp.zeros((batch_size, seq_len, self.vocab_size))
        return type('Output', (), {'logits': logits})()

class Model:
    def __init__(self, model_name, config):
        self.model_name = model_name
        self.config = config
        self.model = DummyCausalLM(self.config['vocab_size'])

    def __call__(self, x):
        return self.model(x).logits

model_name = "gpt2"
# Simulate config as a dict
config = {
    'vocab_size': 50257  # GPT-2 default vocab size
}
vocab_size = config['vocab_size']
sequence_length = 256
batch_size = 32

def get_inputs():
    # Random integer inputs in [0, vocab_size)
    key = jax.random.PRNGKey(0)
    inputs = jax.random.randint(key, (batch_size, sequence_length), 0, vocab_size)
    return [inputs]

def get_init_inputs():
    return [model_name, config]