import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from typing import Any, Callable, Sequence, Optional, Tuple
import functools

def _ntuple(n):
    def parse(x):
        if isinstance(x, (tuple, list)):
            return tuple(x)
        return tuple([x] * n)
    return parse
to_2tuple = _ntuple(2)

class Mlp(nn.Module):
    in_features: int
    hidden_features: Optional[int] = None
    out_features: Optional[int] = None
    act_layer: Callable = nn.gelu
    drop: float = 0.

    @nn.compact
    def __call__(self, x, deterministic=True):
        out_features = self.out_features or self.in_features
        hidden_features = self.hidden_features or self.in_features
        x = nn.Dense(hidden_features)(x)
        x = self.act_layer(x)
        x = nn.Dropout(self.drop)(x, deterministic=deterministic)
        x = nn.Dense(out_features)(x)
        x = nn.Dropout(self.drop)(x, deterministic=deterministic)
        return x

def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.reshape(B, H // window_size, window_size, W // window_size, window_size, C)
    x = jnp.transpose(x, (0, 1, 3, 2, 4, 5))
    windows = x.reshape(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] // (H * W // window_size // window_size))
    x = windows.reshape(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = jnp.transpose(x, (0, 1, 3, 2, 4, 5))
    x = x.reshape(B, H, W, -1)
    return x

class WindowAttention(nn.Module):
    dim: int
    window_size: Tuple[int, int]
    num_heads: int
    qkv_bias: bool = True
    attn_drop: float = 0.
    proj_drop: float = 0.
    pretrained_window_size: Tuple[int, int] = (0, 0)

    def setup(self):
        self.logit_scale = self.param(
            "logit_scale",
            lambda rng, shape: jnp.log(10 * jnp.ones(shape, dtype=jnp.float32)),
            (self.num_heads, 1, 1)
        )

        self.cpb_mlp_dense1 = nn.Dense(512, use_bias=True)
        self.cpb_mlp_dense2 = nn.Dense(self.num_heads, use_bias=False)

        Wh, Ww = self.window_size
        ph, pw = self.pretrained_window_size
        relative_coords_h = jnp.arange(-(Wh - 1), Wh, dtype=jnp.float32)
        relative_coords_w = jnp.arange(-(Ww - 1), Ww, dtype=jnp.float32)
        mesh = jnp.meshgrid(relative_coords_h, relative_coords_w, indexing='ij')
        relative_coords_table = jnp.stack(mesh, axis=-1)[None, ...]  # 1, 2*Wh-1, 2*Ww-1, 2

        if ph > 0:
            relative_coords_table = relative_coords_table.at[..., 0].divide(ph - 1)
            relative_coords_table = relative_coords_table.at[..., 1].divide(pw - 1)
        else:
            relative_coords_table = relative_coords_table.at[..., 0].divide(Wh - 1)
            relative_coords_table = relative_coords_table.at[..., 1].divide(Ww - 1)
        relative_coords_table = relative_coords_table * 8
        relative_coords_table = jnp.sign(relative_coords_table) * jnp.log2(jnp.abs(relative_coords_table) + 1.0) / np.log2(8)
        self.relative_coords_table = self.variable("constants", "relative_coords_table", lambda: relative_coords_table)

        coords_h = jnp.arange(Wh)
        coords_w = jnp.arange(Ww)
        mesh2 = jnp.meshgrid(coords_h, coords_w, indexing='ij')
        coords = jnp.stack(mesh2)  # 2, Wh, Ww
        coords_flatten = coords.reshape(2, -1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = jnp.transpose(relative_coords, (1, 2, 0))  # Wh*Ww, Wh*Ww, 2
        relative_coords = relative_coords.at[:, :, 0].add(Wh - 1)
        relative_coords = relative_coords.at[:, :, 1].add(Ww - 1)
        relative_coords = relative_coords.at[:, :, 0].multiply(2 * Ww - 1)
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.relative_position_index = self.variable("constants", "relative_position_index", lambda: relative_position_index)

        self.qkv = nn.Dense(self.dim * 3, use_bias=False)
        if self.qkv_bias:
            self.q_bias = self.param("q_bias", nn.initializers.zeros, (self.dim,))
            self.v_bias = self.param("v_bias", nn.initializers.zeros, (self.dim,))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop_layer = nn.Dropout(self.attn_drop)
        self.proj = nn.Dense(self.dim)
        self.proj_drop_layer = nn.Dropout(self.proj_drop)

    def __call__(self, x, mask=None, deterministic=True):
        B_, N, C = x.shape
        if self.qkv_bias:
            qkv_bias = jnp.concatenate([
                self.q_bias,
                jnp.zeros_like(self.v_bias),
                self.v_bias
            ])
        else:
            qkv_bias = None
        qkv = self.qkv(x)
        if qkv_bias is not None:
            qkv = qkv + qkv_bias
        qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = jnp.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
        k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
        attn = jnp.einsum('bnqd,bnkd->bnqk', q, k)
        attn = jnp.matmul(q, jnp.swapaxes(k, -2, -1))

        logit_scale = jnp.clip(self.logit_scale, a_max=jnp.log(1. / 0.01)).exp()
        attn = attn * logit_scale

        relative_coords_table = self.relative_coords_table.value
        rel_coords_flat = relative_coords_table.reshape(-1, 2)
        rel_bias = self.cpb_mlp_dense1(rel_coords_flat)
        rel_bias = nn.relu(rel_bias)
        rel_bias = self.cpb_mlp_dense2(rel_bias)
        rel_bias = rel_bias.reshape(-1, self.num_heads)
        relative_position_index = self.relative_position_index.value
        rel_bias = rel_bias[relative_position_index.reshape(-1)]
        rel_bias = rel_bias.reshape(self.window_size[0] * self.window_size[1],
                                   self.window_size[0] * self.window_size[1], self.num_heads)
        rel_bias = jnp.transpose(rel_bias, (2, 0, 1))
        rel_bias = 16 * nn.sigmoid(rel_bias)
        attn = attn + rel_bias[None, ...]

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.reshape(B_ // nW, nW, self.num_heads, N, N) + mask[None, :, None, :, :]
            attn = attn.reshape(-1, self.num_heads, N, N)
            attn = nn.softmax(attn, axis=-1)
        else:
            attn = nn.softmax(attn, axis=-1)

        attn = self.attn_drop_layer(attn, deterministic=deterministic)
        x = jnp.matmul(attn, v)
        x = jnp.transpose(x, (0, 2, 1, 3)).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop_layer(x, deterministic=deterministic)
        return x

class SwinTransformerBlock(nn.Module):
    dim: int
    input_resolution: Tuple[int, int]
    num_heads: int
    window_size: int = 7
    shift_size: int = 0
    mlp_ratio: float = 4.
    qkv_bias: bool = True
    drop: float = 0.
    attn_drop: float = 0.
    drop_path: float = 0.
    act_layer: Callable = nn.gelu
    norm_layer: Callable = nn.LayerNorm
    pretrained_window_size: int = 0

    def setup(self):
        H, W = self.input_resolution
        window_size = self.window_size
        shift_size = self.shift_size
        if min(self.input_resolution) <= self.window_size:
            shift_size = 0
            window_size = min(self.input_resolution)
        self.window_size_ = window_size
        self.shift_size_ = shift_size

        self.norm1 = self.norm_layer()
        self.attn = WindowAttention(
            dim=self.dim,
            window_size=to_2tuple(window_size),
            num_heads=self.num_heads,
            qkv_bias=self.qkv_bias,
            attn_drop=self.attn_drop,
            proj_drop=self.drop,
            pretrained_window_size=to_2tuple(self.pretrained_window_size)
        )
        self.norm2 = self.norm_layer()
        mlp_hidden_dim = int(self.dim * self.mlp_ratio)
        self.mlp = Mlp(in_features=self.dim, hidden_features=mlp_hidden_dim, act_layer=self.act_layer, drop=self.drop)

        if self.shift_size_ > 0:
            img_mask = jnp.zeros((1, H, W, 1))
            h_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
            w_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
            cnt = 0
            mask = np.zeros((1, H, W, 1), dtype=np.float32)
            for h in h_slices:
                for w in w_slices:
                    mask[(slice(None), h, w, slice(None))] = cnt
                    cnt += 1
            mask_windows = window_partition(mask, window_size)
            mask_windows = mask_windows.reshape(-1, window_size * window_size)
            attn_mask = mask_windows[:, None, :] - mask_windows[:, :, None]
            attn_mask = np.where(attn_mask != 0, -100.0, 0.0)
            self.attn_mask = self.variable("constants", "attn_mask", lambda: jnp.array(attn_mask))
        else:
            self.attn_mask = None

    def __call__(self, x, deterministic=True):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W
        shortcut = x
        x = x.reshape(B, H, W, C)

        if self.shift_size_ > 0:
            shifted_x = jnp.roll(x, shift=(-self.shift_size_, -self.shift_size_), axis=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size_)
        x_windows = x_windows.reshape(-1, self.window_size_ * self.window_size_, C)

        attn_mask = self.attn_mask.value if self.attn_mask is not None else None
        attn_windows = self.attn(x_windows, mask=attn_mask, deterministic=deterministic)

        attn_windows = attn_windows.reshape(-1, self.window_size_, self.window_size_, C)
        shifted_x = window_reverse(attn_windows, self.window_size_, H, W)

        if self.shift_size_ > 0:
            x = jnp.roll(shifted_x, shift=(self.shift_size_, self.shift_size_), axis=(1, 2))
        else:
            x = shifted_x
        x = x.reshape(B, H * W, C)
        x = shortcut + self.norm1(x)
        x = x + self.norm2(self.mlp(x, deterministic=deterministic))
        return x

class PatchMerging(nn.Module):
    input_resolution: Tuple[int, int]
    dim: int
    norm_layer: Callable = nn.LayerNorm

    def setup(self):
        self.reduction = nn.Dense(2 * self.dim, use_bias=False)
        self.norm = self.norm_layer()

    def __call__(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W
        assert H % 2 == 0 and W % 2 == 0
        x = x.reshape(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = jnp.concatenate([x0, x1, x2, x3], axis=-1)
        x = x.reshape(B, -1, 4 * C)
        x = self.reduction(x)
        x = self.norm(x)
        return x

class BasicLayer(nn.Module):
    dim: int
    input_resolution: Tuple[int, int]
    depth: int
    num_heads: int
    window_size: int
    mlp_ratio: float = 4.
    qkv_bias: bool = True
    drop: float = 0.
    attn_drop: float = 0.
    drop_path: float = 0.
    norm_layer: Callable = nn.LayerNorm
    downsample: Optional[Any] = None
    use_checkpoint: bool = False
    pretrained_window_size: int = 0

    def setup(self):
        self.blocks = [
            SwinTransformerBlock(
                dim=self.dim,
                input_resolution=self.input_resolution,
                num_heads=self.num_heads,
                window_size=self.window_size,
                shift_size=0 if (i % 2 == 0) else self.window_size // 2,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=self.qkv_bias,
                drop=self.drop,
                attn_drop=self.attn_drop,
                drop_path=self.drop_path if not isinstance(self.drop_path, (list, tuple)) else self.drop_path[i],
                norm_layer=self.norm_layer,
                pretrained_window_size=self.pretrained_window_size
            ) for i in range(self.depth)
        ]
        if self.downsample is not None:
            self.downsample_layer = self.downsample(self.input_resolution, dim=self.dim, norm_layer=self.norm_layer)
        else:
            self.downsample_layer = None

    def __call__(self, x, deterministic=True):
        for blk in self.blocks:
            x = blk(x, deterministic=deterministic)
        if self.downsample_layer is not None:
            x = self.downsample_layer(x)
        return x

class PatchEmbed(nn.Module):
    img_size: int = 224
    patch_size: int = 4
    in_chans: int = 3
    embed_dim: int = 96
    norm_layer: Optional[Callable] = None

    def setup(self):
        img_size = to_2tuple(self.img_size)
        patch_size = to_2tuple(self.patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size_ = img_size
        self.patch_size_ = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.proj = nn.Conv(self.embed_dim, kernel_size=patch_size, strides=patch_size, use_bias=True)
        if self.norm_layer is not None:
            self.norm = self.norm_layer()
        else:
            self.norm = None

    def __call__(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size_[0] and W == self.img_size_[1]
        x = jnp.transpose(x, (0, 2, 3, 1))  # B, H, W, C
        x = self.proj(x)
        x = x.reshape(B, -1, self.embed_dim)
        if self.norm is not None:
            x = self.norm(x)
        return x

class Model(nn.Module):
    img_size: int = 224
    patch_size: int = 4
    in_chans: int = 3
    num_classes: int = 1000
    embed_dim: int = 96
    depths: Sequence[int] = (2, 2, 6, 2)
    num_heads: Sequence[int] = (3, 6, 12, 24)
    window_size: int = 7
    mlp_ratio: float = 4.
    qkv_bias: bool = True
    drop_rate: float = 0.
    attn_drop_rate: float = 0.
    drop_path_rate: float = 0.1
    norm_layer: Callable = nn.LayerNorm
    patch_norm: bool = True
    use_checkpoint: bool = False
    pretrained_window_sizes: Sequence[int] = (0, 0, 0, 0)

    def setup(self):
        self.num_layers = len(self.depths)
        self.num_features = int(self.embed_dim * 2 ** (self.num_layers - 1))
        self.patch_embed = PatchEmbed(
            img_size=self.img_size,
            patch_size=self.patch_size,
            in_chans=self.in_chans,
            embed_dim=self.embed_dim,
            norm_layer=self.norm_layer if self.patch_norm else None
        )
        self.patches_resolution = self.patch_embed.patches_resolution
        self.pos_drop = nn.Dropout(self.drop_rate)
        dpr = np.linspace(0, self.drop_path_rate, sum(self.depths)).tolist()
        self.layers = []
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(self.embed_dim * 2 ** i_layer),
                input_resolution=(self.patches_resolution[0] // (2 ** i_layer),
                                  self.patches_resolution[1] // (2 ** i_layer)),
                depth=self.depths[i_layer],
                num_heads=self.num_heads[i_layer],
                window_size=self.window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=self.qkv_bias,
                drop=self.drop_rate,
                attn_drop=self.attn_drop_rate,
                drop_path=dpr[sum(self.depths[:i_layer]):sum(self.depths[:i_layer + 1])],
                norm_layer=self.norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=self.use_checkpoint,
                pretrained_window_size=self.pretrained_window_sizes[i_layer]
            )
            self.layers.append(layer)
        self.norm = self.norm_layer()
        self.head = nn.Dense(self.num_features if self.num_classes <= 0 else self.num_classes)
        self.avgpool = lambda x: jnp.mean(x, axis=1, keepdims=True)

    def forward_features(self, x, deterministic=True):
        x = self.patch_embed(x)
        x = self.pos_drop(x, deterministic=deterministic)
        for layer in self.layers:
            x = layer(x, deterministic=deterministic)
        x = self.norm(x)
        x = self.avgpool(x)
        x = x.reshape(x.shape[0], -1)
        return x

    def __call__(self, x, deterministic=True):
        x = self.forward_features(x, deterministic=deterministic)
        x = self.head(x)
        return x

batch_size = 10
image_size = 224

def get_inputs():
    return [jnp.array(np.random.rand(batch_size, 3, image_size, image_size), dtype=jnp.float32)]

def get_init_inputs():
    return []