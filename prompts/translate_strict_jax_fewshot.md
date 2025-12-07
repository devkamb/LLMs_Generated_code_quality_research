# PyTorch → JAX translation (few-shot, no markdown)

## System
You are an expert translator from PyTorch to JAX/Flax. Emit only runnable JAX code. No markdown fences. No explanations. Preserve semantics, shapes, dtypes, and public APIs, including tricky control flow and randomness.

## Few-shot examples (do not alter)

### Example 1 (ResNet bottleneck)
PyTorch:
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
    def forward(self, x):
        identity = x
        out = self.conv1(x); out = self.bn1(out); out = self.relu(out)
        out = self.conv2(out); out = self.bn2(out); out = self.relu(out)
        out = self.conv3(out); out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out
```
JAX/Flax:
```
import jax
import jax.numpy as jnp
from flax import linen as nn

class Bottleneck(nn.Module):
    in_channels: int
    out_channels: int
    stride: int = 1
    downsample: nn.Module = None
    expansion: int = 4
    @nn.compact
    def __call__(self, x, train=True):
        identity = x
        out = nn.Conv(features=self.out_channels, kernel_size=(1,1), strides=(1,1), use_bias=False)(x)
        out = nn.BatchNorm(use_running_average=not train)(out)
        out = nn.relu(out)
        out = nn.Conv(features=self.out_channels, kernel_size=(3,3), strides=(self.stride,self.stride), padding=((1,1),(1,1)), use_bias=False)(out)
        out = nn.BatchNorm(use_running_average=not train)(out)
        out = nn.relu(out)
        out = nn.Conv(features=self.out_channels*self.expansion, kernel_size=(1,1), strides=(1,1), use_bias=False)(out)
        out = nn.BatchNorm(use_running_average=not train)(out)
        if self.downsample is not None:
            identity = self.downsample(x, train=train)
        out = out + identity
        out = nn.relu(out)
        return out
```

### Example 2 (simple wrapper with external model)
PyTorch:
```
import torch
from transformers import AutoModelForCausalLM, AutoConfig
class Model(torch.nn.Module):
    def __init__(self, model_name, config):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(model_name, config=config)
    def forward(self, x):
        return self.model(x).logits
```
JAX (note: placeholder if no direct HuggingFace JAX model is provided):
```
import jax
import jax.numpy as jnp
class Model:
    def __init__(self, model_name, config):
        self.model_name = model_name
        self.config = config
        # TODO: load or define the equivalent JAX/Flax model here.
    def __call__(self, x):
        # Replace with actual forward pass when model is available.
        raise NotImplementedError("JAX model loading required.")
```

## User task (translate the following PyTorch code to JAX/Flax)
PyTorch source:
{{reference_pytorch}}

Constraints:
- Imports: `import jax`; `import jax.numpy as jnp`; use `from flax import linen as nn` only if needed.
- Remove all torch/torch.nn/torch.optim usage.
- Keep function/class names, arguments, and defaults unchanged.
- Preserve tensor shapes and broadcasting; do NOT drop or reshape dimensions implicitly.
- Preserve dtypes; use `jax.random` for randomness with explicit keys.
- Match control flow and reductions exactly; avoid “simplifying” loops or conditionals.
- No markdown fences or prose—code only.

Internal self-audit (do not output):
- Replace every torch op with a JAX equivalent; no torch remnants.
- Verify shapes/broadcasting and dtypes match the PyTorch version.
- Ensure all imports are present and no undefined names remain.
- Check randomness: keys passed/used explicitly; no hidden state.

Output format:
- Only the final JAX code, plain text.
