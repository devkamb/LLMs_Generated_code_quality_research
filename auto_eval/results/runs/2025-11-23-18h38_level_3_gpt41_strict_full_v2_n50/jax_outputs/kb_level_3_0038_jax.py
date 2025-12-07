import jax
import jax.numpy as jnp
from flax import linen as nn

class DoubleConv(nn.Module):
    in_channels: int
    out_channels: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(self.out_channels, kernel_size=(3, 3), padding='SAME')(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = nn.softmax(x, axis=-1)
        x = nn.Conv(self.out_channels, kernel_size=(3, 3), padding='SAME')(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = nn.softmax(x, axis=-1)
        return x

class Model(nn.Module):
    in_channels: int
    out_channels: int
    features: int

    @nn.compact
    def __call__(self, x, *, train=True):
        # Encoder
        enc1 = DoubleConv(self.in_channels, self.features)(x)
        enc1_pooled = nn.max_pool(enc1, window_shape=(2, 2), strides=(2, 2), padding='VALID')
        enc2 = DoubleConv(self.features, self.features * 2)(enc1_pooled)
        enc2_pooled = nn.max_pool(enc2, window_shape=(2, 2), strides=(2, 2), padding='VALID')
        enc3 = DoubleConv(self.features * 2, self.features * 4)(enc2_pooled)
        enc3_pooled = nn.max_pool(enc3, window_shape=(2, 2), strides=(2, 2), padding='VALID')
        enc4 = DoubleConv(self.features * 4, self.features * 8)(enc3_pooled)
        enc4_pooled = nn.max_pool(enc4, window_shape=(2, 2), strides=(2, 2), padding='VALID')

        # Bottleneck
        bottleneck = DoubleConv(self.features * 8, self.features * 16)(enc4_pooled)

        # Decoder
        def upconv(x, features):
            # ConvTranspose2d with kernel_size=2, stride=2
            # Use nn.ConvTranspose
            return nn.ConvTranspose(features, kernel_size=(2, 2), strides=(2, 2), padding='SAME')(x)

        dec4 = upconv(bottleneck, self.features * 8)
        # Crop enc4 if needed to match dec4 spatial dims
        dec4 = jnp.concatenate([dec4, crop_to(enc4, dec4)], axis=1)
        dec4 = DoubleConv(self.features * 16, self.features * 8)(dec4)

        dec3 = upconv(dec4, self.features * 4)
        dec3 = jnp.concatenate([dec3, crop_to(enc3, dec3)], axis=1)
        dec3 = DoubleConv(self.features * 8, self.features * 4)(dec3)

        dec2 = upconv(dec3, self.features * 2)
        dec2 = jnp.concatenate([dec2, crop_to(enc2, dec2)], axis=1)
        dec2 = DoubleConv(self.features * 4, self.features * 2)(dec2)

        dec1 = upconv(dec2, self.features)
        dec1 = jnp.concatenate([dec1, crop_to(enc1, dec1)], axis=1)
        dec1 = DoubleConv(self.features * 2, self.features)(dec1)

        out = nn.Conv(self.out_channels, kernel_size=(1, 1))(dec1)
        return out

def crop_to(enc, dec):
    # enc, dec: (batch, channels, h, w)
    # Crop enc spatial dims to match dec
    h_enc, w_enc = enc.shape[2], enc.shape[3]
    h_dec, w_dec = dec.shape[2], dec.shape[3]
    dh = h_enc - h_dec
    dw = w_enc - w_dec
    h_start = dh // 2
    w_start = dw // 2
    return enc[:, :, h_start:h_start + h_dec, w_start:w_start + w_dec]

batch_size = 8
in_channels = 8
out_channels = 4
height = 64
width = 512
features = 64

def get_inputs():
    # Return a list with a single input array
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, features]