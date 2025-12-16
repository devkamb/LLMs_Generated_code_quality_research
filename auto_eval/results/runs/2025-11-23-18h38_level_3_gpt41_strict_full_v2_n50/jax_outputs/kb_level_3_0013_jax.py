import jax
import jax.numpy as jnp
from flax import linen as nn

class MBConv(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    expand_ratio: int

    @nn.compact
    def __call__(self, x, train=True):
        use_residual = (self.stride == 1 and self.in_channels == self.out_channels)
        hidden_dim = self.in_channels * self.expand_ratio

        out = x
        if self.expand_ratio != 1:
            out = nn.Conv(features=hidden_dim, kernel_size=(1,1), strides=(1,1), padding='VALID', use_bias=False, name='expand_conv')(out)
            out = nn.BatchNorm(use_running_average=not train, name='expand_bn')(out)
            out = nn.relu6(out)

        # Depthwise convolution
        out = nn.Conv(
            features=hidden_dim,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.kernel_size//2, self.kernel_size//2), (self.kernel_size//2, self.kernel_size//2)],
            feature_group_count=hidden_dim,
            use_bias=False,
            name='depthwise_conv'
        )(out)
        out = nn.BatchNorm(use_running_average=not train, name='depthwise_bn')(out)
        out = nn.relu6(out)

        # Project
        out = nn.Conv(features=self.out_channels, kernel_size=(1,1), strides=(1,1), padding='VALID', use_bias=False, name='project_conv')(out)
        out = nn.BatchNorm(use_running_average=not train, name='project_bn')(out)

        if use_residual:
            out = out + x

        return out

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, train=True):
        # Initial conv
        x = nn.Conv(features=32, kernel_size=(3,3), strides=(2,2), padding=[(1,1),(1,1)], use_bias=False, name='conv1')(x)
        x = nn.BatchNorm(use_running_average=not train, name='bn1')(x)
        x = nn.relu(x)

        # MBConv blocks
        x = MBConv(32, 16, kernel_size=3, stride=1, expand_ratio=1, name='mbconv1')(x, train=train)
        x = MBConv(16, 24, kernel_size=3, stride=2, expand_ratio=6, name='mbconv2')(x, train=train)
        x = MBConv(24, 24, kernel_size=3, stride=1, expand_ratio=6, name='mbconv3')(x, train=train)
        x = MBConv(24, 40, kernel_size=5, stride=2, expand_ratio=6, name='mbconv4')(x, train=train)
        x = MBConv(40, 40, kernel_size=5, stride=1, expand_ratio=6, name='mbconv5')(x, train=train)
        x = MBConv(40, 80, kernel_size=3, stride=2, expand_ratio=6, name='mbconv6')(x, train=train)
        x = MBConv(80, 80, kernel_size=3, stride=1, expand_ratio=6, name='mbconv7')(x, train=train)
        x = MBConv(80, 112, kernel_size=5, stride=1, expand_ratio=6, name='mbconv8')(x, train=train)
        x = MBConv(112, 112, kernel_size=5, stride=1, expand_ratio=6, name='mbconv9')(x, train=train)
        x = MBConv(112, 192, kernel_size=5, stride=2, expand_ratio=6, name='mbconv10')(x, train=train)
        x = MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6, name='mbconv11')(x, train=train)
        x = MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6, name='mbconv12')(x, train=train)
        x = MBConv(192, 320, kernel_size=3, stride=1, expand_ratio=6, name='mbconv13')(x, train=train)

        # Final conv
        x = nn.Conv(features=1280, kernel_size=(1,1), strides=(1,1), padding='VALID', use_bias=False, name='conv2')(x)
        x = nn.BatchNorm(use_running_average=not train, name='bn2')(x)
        x = nn.relu(x)

        # Adaptive avg pool to (1,1)
        x = jnp.mean(x, axis=(2,3), keepdims=True)
        x = x.reshape((x.shape[0], -1))

        # FC
        x = nn.Dense(features=self.num_classes, name='fc')(x)
        return x

# Test code
batch_size = 10
num_classes = 1000

def get_inputs():
    return [jnp.ones((batch_size, 3, 224, 224), dtype=jnp.float32)]

def get_init_inputs():
    return [num_classes]