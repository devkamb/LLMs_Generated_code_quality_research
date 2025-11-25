import jax
import jax.numpy as jnp
from flax import linen as nn

class Conv2d(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int

    @nn.compact
    def __call__(self, x):
        # x: (B, C, H, W) -> (B, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 1))
        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            use_bias=True,
            kernel_init=nn.initializers.lecun_normal()
        )
        x = conv(x)
        # (B, H', W', out_channels) -> (B, out_channels, H', W')
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

class Linear(nn.Module):
    in_features: int
    out_features: int

    @nn.compact
    def __call__(self, x):
        dense = nn.Dense(features=self.out_features, use_bias=True)
        return dense(x)

class MLP(nn.Module):
    embed_dim: int
    mlp_dim: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.mlp_dim)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.embed_dim)(x)
        return x

class TransformerEncoderLayer(nn.Module):
    embed_dim: int
    num_heads: int
    mlp_dim: int

    @nn.compact
    def __call__(self, x):
        # x: (B, N, D)
        # LayerNorm + MultiHead Self-Attention
        y = nn.LayerNorm()(x)
        y = nn.SelfAttention(
            num_heads=self.num_heads,
            qkv_features=self.embed_dim,
            out_features=self.embed_dim,
            use_bias=True,
            broadcast_dropout=False,
            dropout_rate=0.0
        )(y)
        x = x + y
        # LayerNorm + MLP
        y = nn.LayerNorm()(x)
        y = MLP(self.embed_dim, self.mlp_dim)(y)
        x = x + y
        return x

class Model(nn.Module):
    num_classes: int
    embed_dim: int = 512
    num_heads: int = 8
    num_layers: int = 6
    mlp_ratio: float = 4.0
    patch_size: int = 4
    in_channels: int = 3
    image_size: int = 32

    def setup(self):
        self.conv1 = Conv2d(
            in_channels=self.in_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )
        num_patches = (self.image_size // self.patch_size) ** 2
        self.num_patches = num_patches
        self.linear_proj = Linear(
            in_features=self.embed_dim * num_patches,
            out_features=self.embed_dim
        )
        self.transformer_layers = [
            TransformerEncoderLayer(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                mlp_dim=int(self.embed_dim * self.mlp_ratio)
            ) for _ in range(self.num_layers)
        ]
        self.cls_token = self.param(
            'cls_token',
            nn.initializers.zeros,
            (1, 1, self.embed_dim)
        )
        self.fc_out = Linear(
            in_features=self.embed_dim,
            out_features=self.num_classes
        )

    def __call__(self, x):
        # x: (B, C, H, W)
        B = x.shape[0]
        x = self.conv1(x)  # (B, embed_dim, H/patch, W/patch)
        x = x.reshape((B, -1))  # (B, embed_dim * num_patches)
        x = self.linear_proj(x)  # (B, embed_dim)
        cls_tokens = jnp.tile(self.cls_token, (B, 1, 1))  # (B, 1, embed_dim)
        x = jnp.expand_dims(x, axis=1)  # (B, 1, embed_dim)
        x = jnp.concatenate([cls_tokens, x], axis=1)  # (B, 2, embed_dim)
        for layer in self.transformer_layers:
            x = layer(x)
        logits = self.fc_out(x[:, 0])  # (B, num_classes)
        return logits

# === Test config ===
batch_size = 10
image_size = 32
embed_dim = 128
in_channels = 3
num_heads = 4
num_classes = 1000

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, in_channels, image_size, image_size),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [num_classes, embed_dim, num_heads]