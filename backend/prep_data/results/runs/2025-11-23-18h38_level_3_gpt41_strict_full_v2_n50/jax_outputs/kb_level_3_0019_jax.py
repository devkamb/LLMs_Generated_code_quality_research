import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Any, Callable
import numpy as np

class MLP(nn.Module):
    dim: int
    mlp_dim: int
    dropout: float

    @nn.compact
    def __call__(self, x, train: bool):
        x = nn.Dense(self.mlp_dim)(x)
        x = nn.gelu(x)
        x = nn.Dropout(self.dropout)(x, deterministic=not train)
        x = nn.Dense(self.dim)(x)
        x = nn.Dropout(self.dropout)(x, deterministic=not train)
        return x

class TransformerEncoderLayer(nn.Module):
    dim: int
    heads: int
    mlp_dim: int
    dropout: float

    @nn.compact
    def __call__(self, x, train: bool):
        # Multi-head self-attention
        residual = x
        x = nn.LayerNorm()(x)
        x = nn.SelfAttention(
            num_heads=self.heads,
            qkv_features=self.dim,
            out_features=self.dim,
            dropout_rate=self.dropout,
            deterministic=not train,
        )(x)
        x = nn.Dropout(self.dropout)(x, deterministic=not train)
        x = x + residual

        # MLP
        residual = x
        x = nn.LayerNorm()(x)
        x = MLP(dim=self.dim, mlp_dim=self.mlp_dim, dropout=self.dropout)(x, train)
        x = x + residual
        return x

class TransformerEncoder(nn.Module):
    dim: int
    depth: int
    heads: int
    mlp_dim: int
    dropout: float

    @nn.compact
    def __call__(self, x, train: bool):
        for _ in range(self.depth):
            x = TransformerEncoderLayer(
                dim=self.dim,
                heads=self.heads,
                mlp_dim=self.mlp_dim,
                dropout=self.dropout
            )(x, train)
        return x

class Model(nn.Module):
    image_size: int
    patch_size: int
    num_classes: int
    dim: int
    depth: int
    heads: int
    mlp_dim: int
    channels: int = 3
    dropout: float = 0.1
    emb_dropout: float = 0.1

    def setup(self):
        assert self.image_size % self.patch_size == 0, "Image dimensions must be divisible by the patch size."
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.patch_dim = self.channels * self.patch_size ** 2

        self.patch_to_embedding = nn.Dense(self.dim)
        self.pos_embedding = self.param(
            'pos_embedding',
            nn.initializers.normal(stddev=1.0),
            (1, self.num_patches + 1, self.dim)
        )
        self.cls_token = self.param(
            'cls_token',
            nn.initializers.normal(stddev=1.0),
            (1, 1, self.dim)
        )
        self.dropout_layer = nn.Dropout(self.emb_dropout)
        self.transformer = TransformerEncoder(
            dim=self.dim,
            depth=self.depth,
            heads=self.heads,
            mlp_dim=self.mlp_dim,
            dropout=self.dropout
        )
        self.mlp_head = nn.Sequential([
            nn.Dense(self.mlp_dim),
            nn.gelu,
            nn.Dropout(self.dropout),
            nn.Dense(self.num_classes)
        ])

    def __call__(self, img, train: bool = True):
        # img: (batch, channels, image_size, image_size)
        B = img.shape[0]
        p = self.patch_size
        # Convert to patches
        # (B, C, H, W) -> (B, num_patches, patch_dim)
        h = w = self.image_size
        assert img.shape[2] == h and img.shape[3] == w
        # Rearrange using jax.lax APIs
        # Step 1: reshape to (B, C, h//p, p, w//p, p)
        img = img.reshape(B, self.channels, h // p, p, w // p, p)
        # Step 2: transpose to (B, h//p, w//p, C, p, p)
        img = img.transpose(0, 2, 4, 1, 3, 5)
        # Step 3: reshape to (B, num_patches, patch_dim)
        img = img.reshape(B, self.num_patches, self.patch_dim)
        x = self.patch_to_embedding(img)
        # Add class token
        cls_tokens = jnp.tile(self.cls_token, (B, 1, 1))
        x = jnp.concatenate([cls_tokens, x], axis=1)
        x = x + self.pos_embedding
        x = self.dropout_layer(x, deterministic=not train)
        x = self.transformer(x, train)
        x = x[:, 0]  # take cls token
        for layer in self.mlp_head:
            if isinstance(layer, nn.Dropout):
                x = layer(x, deterministic=not train)
            elif callable(layer):
                x = layer(x)
            else:
                x = layer(x)
        return x

# Test code
image_size = 224
patch_size = 16
num_classes = 10
dim = 512
depth = 6
heads = 8
mlp_dim = 2048
channels = 3
dropout = 0.0
emb_dropout = 0.0

def get_inputs():
    # Return a list with a single input array of shape (2, channels, image_size, image_size)
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((2, channels, image_size, image_size), dtype=np.float32)
    return [jnp.array(arr)]

def get_init_inputs():
    return [image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels, dropout, emb_dropout]