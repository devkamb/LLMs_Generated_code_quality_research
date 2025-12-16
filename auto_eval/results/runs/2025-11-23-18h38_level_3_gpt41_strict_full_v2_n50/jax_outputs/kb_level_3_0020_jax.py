import jax
import jax.numpy as jnp
from flax import linen as nn
import numpy as np
from functools import partial
from itertools import repeat
import collections.abc

def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse
to_2tuple = _ntuple(2)

class Mlp(nn.Module):
    in_features: int
    hidden_features: int = None
    out_features: int = None
    act_layer: callable = nn.gelu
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

class SwinMLPBlock(nn.Module):
    dim: int
    input_resolution: tuple
    num_heads: int
    window_size: int = 7
    shift_size: int = 0
    mlp_ratio: float = 4.
    drop: float = 0.
    drop_path: float = 0.
    act_layer: callable = nn.gelu
    norm_layer: callable = nn.LayerNorm

    @nn.compact
    def __call__(self, x, deterministic=True):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm_layer()(x)
        x = x.reshape(B, H, W, C)

        # window/shift logic
        window_size = self.window_size
        shift_size = self.shift_size
        if min(self.input_resolution) <= window_size:
            shift_size = 0
            window_size = min(self.input_resolution)
        assert 0 <= shift_size < window_size, "shift_size must in 0-window_size"

        padding = [window_size - shift_size, shift_size,
                   window_size - shift_size, shift_size]  # P_l,P_r,P_t,P_b

        # shift
        if shift_size > 0:
            P_l, P_r, P_t, P_b = padding
            # pad order: ((before_H, after_H), (before_W, after_W))
            x = jnp.pad(x, ((0,0), (P_t, P_b), (P_l, P_r), (0,0)), mode='constant')
        _B, _H, _W, _C = x.shape

        # partition windows
        x_windows = window_partition(x, window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.reshape(-1, window_size * window_size, C)  # nW*B, window_size*window_size, C

        # Window/Shifted-Window Spatial MLP
        nH = self.num_heads
        x_windows_heads = x_windows.reshape(-1, window_size * window_size, nH, C // nH)
        x_windows_heads = jnp.transpose(x_windows_heads, (0, 2, 1, 3))  # nW*B, nH, window_size*window_size, C//nH
        x_windows_heads = x_windows_heads.reshape(-1, nH * window_size * window_size, C // nH)

        # Grouped Conv1D: implement as DenseGeneral with axis splitting
        # (batch, length, features) -> (batch, length, features)
        # groups = nH, features = C//nH
        def grouped_dense(x, features, groups, name=None):
            # x: (batch, length, features)
            in_features = x.shape[-1]
            assert in_features * groups == features
            x = x.reshape(x.shape[0], x.shape[1] * groups, in_features // groups)
            x = nn.DenseGeneral(features=(features//groups,), axis=-1, name=name)(x)
            x = x.reshape(x.shape[0], features)
            return x

        # Instead, use Conv1D with groups
        spatial_mlp = nn.Conv(features=nH * window_size * window_size,
                              kernel_size=(1,),
                              feature_group_count=nH,
                              name='spatial_mlp')
        # But Flax Conv expects (batch, length, channels)
        # So swap axes
        x_windows_heads = jnp.transpose(x_windows_heads, (0,2,1))  # (batch, features, length)
        spatial_mlp_windows = spatial_mlp(x_windows_heads)
        spatial_mlp_windows = jnp.transpose(spatial_mlp_windows, (0,2,1))  # (batch, length, features)
        spatial_mlp_windows = spatial_mlp_windows.reshape(-1, nH, window_size * window_size, C // nH)
        spatial_mlp_windows = jnp.transpose(spatial_mlp_windows, (0,2,1,3))
        spatial_mlp_windows = spatial_mlp_windows.reshape(-1, window_size * window_size, C)

        # merge windows
        spatial_mlp_windows = spatial_mlp_windows.reshape(-1, window_size, window_size, C)
        x = window_reverse(spatial_mlp_windows, window_size, _H, _W)  # B H' W' C

        # reverse shift
        if shift_size > 0:
            P_l, P_r, P_t, P_b = padding
            x = x[:, P_t:_H-P_b, P_l:_W-P_r, :]
        x = x.reshape(B, H * W, C)

        # FFN
        x = shortcut + x
        x = x + Mlp(self.dim, int(self.dim * self.mlp_ratio), act_layer=self.act_layer, drop=self.drop)(self.norm_layer()(x), deterministic=deterministic)
        return x

class PatchMerging(nn.Module):
    input_resolution: tuple
    dim: int
    norm_layer: callable = nn.LayerNorm

    @nn.compact
    def __call__(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.reshape(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = jnp.concatenate([x0, x1, x2, x3], axis=-1)  # B H/2 W/2 4*C
        x = x.reshape(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm_layer()(x)
        x = nn.Dense(2 * C, use_bias=False)(x)
        return x

class BasicLayer(nn.Module):
    dim: int
    input_resolution: tuple
    depth: int
    num_heads: int
    window_size: int
    mlp_ratio: float = 4.
    drop: float = 0.
    drop_path: float = 0.
    norm_layer: callable = nn.LayerNorm
    downsample: callable = None
    use_checkpoint: bool = False

    @nn.compact
    def __call__(self, x, deterministic=True):
        for i in range(self.depth):
            x = SwinMLPBlock(
                dim=self.dim,
                input_resolution=self.input_resolution,
                num_heads=self.num_heads,
                window_size=self.window_size,
                shift_size=0 if (i % 2 == 0) else self.window_size // 2,
                mlp_ratio=self.mlp_ratio,
                drop=self.drop,
                drop_path=self.drop_path if not isinstance(self.drop_path, (list, tuple)) else self.drop_path[i],
                norm_layer=self.norm_layer
            )(x, deterministic=deterministic)
        if self.downsample is not None:
            x = self.downsample(self.input_resolution, dim=self.dim, norm_layer=self.norm_layer)(x)
        return x

class PatchEmbed(nn.Module):
    img_size: int = 224
    patch_size: int = 4
    in_chans: int = 3
    embed_dim: int = 96
    norm_layer: callable = None

    def setup(self):
        img_size = to_2tuple(self.img_size)
        patch_size = to_2tuple(self.patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.proj = nn.Conv(self.embed_dim, kernel_size=self.patch_size, strides=self.patch_size)
        if self.norm_layer is not None:
            self.norm = self.norm_layer()
        else:
            self.norm = None

    def __call__(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = jnp.transpose(x, (0,2,3,1))  # (B, H, W, C)
        x = self.proj(x)  # (B, H', W', embed_dim)
        x = x.reshape(B, -1, self.embed_dim)  # (B, Ph*Pw, C)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

class Model(nn.Module):
    img_size: int = 224
    patch_size: int = 4
    in_chans: int = 3
    num_classes: int = 1000
    embed_dim: int = 96
    depths: list = (2, 2, 6, 2)
    num_heads: list = (3, 6, 12, 24)
    window_size: int = 7
    mlp_ratio: float = 4.
    drop_rate: float = 0.
    drop_path_rate: float = 0.1
    norm_layer: callable = nn.LayerNorm
    patch_norm: bool = True
    use_checkpoint: bool = False

    def setup(self):
        self.num_layers = len(self.depths)
        self.num_features = int(self.embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = self.mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=self.img_size, patch_size=self.patch_size, in_chans=self.in_chans, embed_dim=self.embed_dim,
            norm_layer=self.norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.pos_drop = nn.Dropout(self.drop_rate)

        # stochastic depth
        dpr = np.linspace(0, self.drop_path_rate, sum(self.depths)).tolist()

        # build layers
        self.layers = []
        for i_layer in range(self.num_layers):
            downsample = PatchMerging if (i_layer < self.num_layers - 1) else None
            layer = BasicLayer(
                dim=int(self.embed_dim * 2 ** i_layer),
                input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                  patches_resolution[1] // (2 ** i_layer)),
                depth=self.depths[i_layer],
                num_heads=self.num_heads[i_layer],
                window_size=self.window_size,
                mlp_ratio=self.mlp_ratio,
                drop=self.drop_rate,
                drop_path=dpr[sum(self.depths[:i_layer]):sum(self.depths[:i_layer + 1])],
                norm_layer=self.norm_layer,
                downsample=downsample,
                use_checkpoint=self.use_checkpoint
            )
            self.layers.append(layer)
        self.layers = self.layers

        self.norm = self.norm_layer()
        self.head = nn.Dense(self.num_classes) if self.num_classes > 0 else lambda x: x

    def __call__(self, x, deterministic=True):
        x = self.patch_embed(x)
        x = self.pos_drop(x, deterministic=deterministic)
        for layer in self.layers:
            x = layer(x, deterministic=deterministic)
        x = self.norm(x)  # B L C
        x = jnp.mean(x, axis=1)  # global average pooling over sequence
        x = self.head(x)
        return x

batch_size = 10
image_size = 224

def get_inputs():
    return [jnp.array(np.random.rand(batch_size, 3, image_size, image_size), dtype=jnp.float32)]

def get_init_inputs():
    return []