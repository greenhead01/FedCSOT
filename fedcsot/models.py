import torch
from torch import nn


def _named_param_keys(module, prefix):
    return [f"{prefix}.{name}" for name, _ in module.named_parameters()]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return self.relu(out)


class ResNet18(nn.Module):
    """ResNet18 backbone adapted for small image datasets."""

    def __init__(self, in_channels=3, out_dim=10, width_mult=1.0):
        super().__init__()
        self.width_mult = width_mult

        c1 = int(64 * width_mult)
        c2 = int(128 * width_mult)
        c3 = int(256 * width_mult)
        c4 = int(512 * width_mult)

        self.in_planes = c1
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(c1, 2, stride=1)
        self.layer2 = self._make_layer(c2, 2, stride=2)
        self.layer3 = self._make_layer(c3, 2, stride=2)
        self.layer4 = self._make_layer(c4, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c4 * BasicBlock.expansion, out_dim)

        self.weight_keys = [
            _named_param_keys(self.conv1, "conv1"),
            _named_param_keys(self.bn1, "bn1"),
            _named_param_keys(self.layer1[0], "layer1.0"),
            _named_param_keys(self.layer1[1], "layer1.1"),
            _named_param_keys(self.layer2[0], "layer2.0"),
            _named_param_keys(self.layer2[1], "layer2.1"),
            _named_param_keys(self.layer3[0], "layer3.0"),
            _named_param_keys(self.layer3[1], "layer3.1"),
            _named_param_keys(self.layer4[0], "layer4.0"),
            _named_param_keys(self.layer4[1], "layer4.1"),
            _named_param_keys(self.fc, "fc"),
        ]
        self._initialize_weights()

    def _make_layer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.in_planes != planes * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes * BasicBlock.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * BasicBlock.expansion),
            )

        layers = [BasicBlock(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes * BasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

        for module in self.modules():
            if isinstance(module, BasicBlock):
                nn.init.constant_(module.bn2.weight, 0)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual block."""

    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride,
                      padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    """MobileNetV2 backbone adapted for small image datasets."""

    def __init__(self, in_channels=3, out_dim=10, width_mult=1.0):
        super().__init__()
        self.width_mult = width_mult
        self.cfgs = [
            [1, 16, 1, 1],
            [6, 24, 2, 1],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        input_channel = int(32 * width_mult)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, input_channel, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True),
        )
        self.layers = self._make_layers(input_channel, width_mult)
        output_channel = int(1280 * width_mult) if width_mult > 1.0 else 1280
        self.conv_last = nn.Sequential(
            nn.Conv2d(int(320 * width_mult), output_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU6(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(output_channel, out_dim),
        )

        self._build_weight_keys()
        self._initialize_weights()

    def _make_layers(self, input_channel, width_mult):
        layers = []
        for expand_ratio, channels, num_blocks, stride in self.cfgs:
            output_channel = int(channels * width_mult)
            for block_idx in range(num_blocks):
                block_stride = stride if block_idx == 0 else 1
                layers.append(InvertedResidual(input_channel, output_channel,
                                               block_stride, expand_ratio))
                input_channel = output_channel
        return nn.Sequential(*layers)

    def _build_weight_keys(self):
        self.weight_keys = [_named_param_keys(self.conv1, "conv1")]

        mobile_groups = [
            (0, 1),
            (1, 3),
            (3, 6),
            (6, 10),
            (10, 13),
            (13, len(self.layers)),
        ]
        for start, end in mobile_groups:
            group_keys = []
            for layer_idx in range(start, end):
                group_keys.extend(_named_param_keys(self.layers[layer_idx], f"layers.{layer_idx}"))
            self.weight_keys.append(group_keys)

        self.weight_keys[-1].extend(_named_param_keys(self.conv_last, "conv_last"))
        self.weight_keys[-1].extend(_named_param_keys(self.classifier, "classifier"))

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layers(x)
        x = self.conv_last(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class ProxyResidualBlock(nn.Module):
    """Residual block used by the proxy extractor."""

    def __init__(self, channels, dropout_rate=0.05):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class ProxyExtractor(nn.Module):
    """Proxy feature extractor used for cross-architecture alignment."""

    def __init__(self, in_channels=3, ct=384, dropout_rate=0.05):
        super().__init__()
        self.ct = ct
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            ProxyResidualBlock(64, dropout_rate),
            ProxyResidualBlock(64, dropout_rate),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            ProxyResidualBlock(128, dropout_rate),
            ProxyResidualBlock(128, dropout_rate),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.stage3 = nn.Sequential(
            ProxyResidualBlock(256, dropout_rate),
            ProxyResidualBlock(256, dropout_rate),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(256, ct, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ct),
            nn.ReLU(inplace=True),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.proj(x)


class ShuffleUnit(nn.Module):
    """ShuffleNetV2 unit."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        branch_channels = out_channels // 2

        if stride == 2:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                          padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
            )
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=stride,
                          padding=1, groups=branch_channels, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = None
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels // 2, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1,
                          padding=1, groups=branch_channels, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
            )

    def forward(self, x):
        if self.stride == 2:
            out = torch.cat([self.branch1(x), self.branch2(x)], dim=1)
        else:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat([x1, self.branch2(x2)], dim=1)
        return self.channel_shuffle(out, groups=2)

    @staticmethod
    def channel_shuffle(x, groups):
        batch_size, channels, height, width = x.size()
        channels_per_group = channels // groups
        x = x.view(batch_size, groups, channels_per_group, height, width)
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, channels, height, width)


class ShuffleNetV2(nn.Module):
    """ShuffleNetV2 backbone."""

    def __init__(self, in_channels=3, out_dim=10, width_mult=0.5):
        super().__init__()
        self.width_mult = width_mult
        if width_mult == 0.5:
            stages_out_channels = [24, 48, 96, 192, 1024]
        elif width_mult == 1.0:
            stages_out_channels = [24, 116, 232, 464, 1024]
        else:
            stages_out_channels = [
                24,
                int(48 * width_mult / 0.5),
                int(96 * width_mult / 0.5),
                int(192 * width_mult / 0.5),
                1024,
            ]

        self.stages_out_channels = stages_out_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, stages_out_channels[0], kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stages_out_channels[0]),
            nn.ReLU(inplace=True),
        )
        self.stage2 = self._make_stage(stages_out_channels[0], stages_out_channels[1],
                                       repeat=4, stride=2)
        self.stage3 = self._make_stage(stages_out_channels[1], stages_out_channels[2],
                                       repeat=8, stride=2)
        self.stage4 = self._make_stage(stages_out_channels[2], stages_out_channels[3],
                                       repeat=4, stride=2)
        self.conv5 = nn.Sequential(
            nn.Conv2d(stages_out_channels[3], stages_out_channels[4],
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(stages_out_channels[4]),
            nn.ReLU(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stages_out_channels[4], out_dim)

        self._build_weight_keys()
        self._initialize_weights()

    def _make_stage(self, in_channels, out_channels, repeat, stride):
        layers = [ShuffleUnit(in_channels, out_channels, stride=stride)]
        for _ in range(1, repeat):
            layers.append(ShuffleUnit(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _build_weight_keys(self):
        self.weight_keys = [
            _named_param_keys(self.conv1, "conv1"),
            _named_param_keys(self.stage2, "stage2"),
            _named_param_keys(self.stage3, "stage3"),
            _named_param_keys(self.stage4, "stage4"),
            _named_param_keys(self.conv5, "conv5") + _named_param_keys(self.fc, "fc"),
        ]

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class Fire(nn.Module):
    """SqueezeNet Fire module."""

    def __init__(self, in_planes, squeeze_planes, expand1x1_planes, expand3x3_planes):
        super().__init__()
        self.expand1x1_planes = expand1x1_planes
        self.expand3x3_planes = expand3x3_planes
        self.squeeze = nn.Conv2d(in_planes, squeeze_planes, kernel_size=1, bias=False)
        self.squeeze_bn = nn.BatchNorm2d(squeeze_planes)
        self.squeeze_activation = nn.ReLU(inplace=True)
        self.expand1x1 = nn.Conv2d(squeeze_planes, expand1x1_planes, kernel_size=1, bias=False)
        self.expand1x1_bn = nn.BatchNorm2d(expand1x1_planes)
        self.expand1x1_activation = nn.ReLU(inplace=True)
        self.expand3x3 = nn.Conv2d(squeeze_planes, expand3x3_planes, kernel_size=3,
                                   padding=1, bias=False)
        self.expand3x3_bn = nn.BatchNorm2d(expand3x3_planes)
        self.expand3x3_activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.squeeze_activation(self.squeeze_bn(self.squeeze(x)))
        out_1x1 = self.expand1x1_activation(self.expand1x1_bn(self.expand1x1(x)))
        out_3x3 = self.expand3x3_activation(self.expand3x3_bn(self.expand3x3(x)))
        return torch.cat([out_1x1, out_3x3], dim=1)

    def get_output_channels(self):
        return self.expand1x1_planes + self.expand3x3_planes


class SqueezeNet(nn.Module):
    """SqueezeNet-1.1 backbone adapted for small image datasets."""

    def __init__(self, in_channels=3, out_dim=10, version="1.1"):
        super().__init__()
        if version != "1.1":
            raise ValueError("Only SqueezeNet version '1.1' is supported.")

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.fire2 = Fire(64, 16, 64, 64)
        self.fire3 = Fire(128, 16, 64, 64)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fire4 = Fire(128, 32, 128, 128)
        self.fire5 = Fire(256, 32, 128, 128)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fire6 = Fire(256, 48, 192, 192)
        self.fire7 = Fire(384, 48, 192, 192)
        self.fire8 = Fire(384, 64, 256, 256)
        self.fire9 = Fire(512, 64, 256, 256)
        self.dropout = nn.Dropout(p=0.5)
        self.conv10 = nn.Conv2d(512, out_dim, kernel_size=1, bias=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fe_output_channels = 512

        self._build_weight_keys()
        self._initialize_weights()

    def _build_weight_keys(self):
        self.weight_keys = [
            _named_param_keys(self.conv1, "conv1"),
            _named_param_keys(self.fire2, "fire2") + _named_param_keys(self.fire3, "fire3"),
            _named_param_keys(self.fire4, "fire4") + _named_param_keys(self.fire5, "fire5"),
            _named_param_keys(self.fire6, "fire6") + _named_param_keys(self.fire7, "fire7"),
            _named_param_keys(self.fire8, "fire8")
            + _named_param_keys(self.fire9, "fire9")
            + _named_param_keys(self.conv10, "conv10"),
        ]

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.fire2(x)
        x = self.fire3(x)
        x = self.maxpool1(x)
        x = self.fire4(x)
        x = self.fire5(x)
        x = self.maxpool2(x)
        x = self.fire6(x)
        x = self.fire7(x)
        x = self.fire8(x)
        x = self.fire9(x)
        x = self.dropout(x)
        x = self.conv10(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def get_fe_output_channels(self):
        return self.fe_output_channels

    def extract_features(self, x, return_stage=4):
        x = self.conv1(x)
        if return_stage == 1:
            return x

        x = self.fire2(x)
        x = self.fire3(x)
        x = self.maxpool1(x)
        if return_stage == 2:
            return x

        x = self.fire4(x)
        x = self.fire5(x)
        x = self.maxpool2(x)
        if return_stage == 3:
            return x

        x = self.fire6(x)
        x = self.fire7(x)
        x = self.fire8(x)
        x = self.fire9(x)
        return x
