from collections import OrderedDict

import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm
import numpy as np
import math
import torch


class CNN_1(nn.Module):
    def __init__(self, in_channels=3, n_kernels=16, out_dim=10):
        super(CNN_1, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, n_kernels, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(n_kernels, 2* n_kernels, 5)
        self.fc1 = nn.Linear(2* n_kernels * 5 * 5, 2000)
        self.fc2 = nn.Linear(2000, 500)
        self.fc3 = nn.Linear(500, out_dim)

        # 添加全局参数weight_keys
        self.weight_keys = [['conv1.weight', 'conv1.bias'],
                            ['conv2.weight', 'conv2.bias'],
                            ['fc1.weight', 'fc1.bias'],
                            ['fc2.weight', 'fc2.bias'],
                            ['fc3.weight', 'fc3.bias']]

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# 添加BasicBlock类定义
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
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

        out += identity
        out = self.relu(out)

        return out

    
class ResNet18(nn.Module):
    """针对CIFAR-10/100优化的ResNet18模型"""
    def __init__(self, in_channels=3, out_dim=10, width_mult=1.0):
        super(ResNet18, self).__init__()

        self.width_mult = width_mult
        c1 = int(64 * width_mult)
        c2 = int(128 * width_mult)
        c3 = int(256 * width_mult)
        c4 = int(512 * width_mult)

        self.in_planes = c1
        
        # CIFAR优化：使用3×3卷积，stride=1，无maxpool
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, 
                              padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.relu = nn.ReLU(inplace=True)
        
        # 残差层
        self.layer1 = self._make_layer(c1, 2, stride=1)
        self.layer2 = self._make_layer(c2, 2, stride=2)
        self.layer3 = self._make_layer(c3, 2, stride=2)
        self.layer4 = self._make_layer(c4, 2, stride=2)
        
        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c4 * BasicBlock.expansion, out_dim)
        
        # 权重初始化
        self._initialize_weights()

        # 添加全局参数weight_keys
        self.weight_keys = [
            # 1. 初始卷积层
            ['conv1.weight'],
            ['bn1.weight', 'bn1.bias'],

            # 2. 残差层 Layer 1
            ['layer1.0.conv1.weight', 'layer1.0.bn1.weight', 'layer1.0.bn1.bias', 'layer1.0.conv2.weight', 'layer1.0.bn2.weight', 'layer1.0.bn2.bias'],
            ['layer1.1.conv1.weight', 'layer1.1.bn1.weight', 'layer1.1.bn1.bias', 'layer1.1.conv2.weight', 'layer1.1.bn2.weight', 'layer1.1.bn2.bias'],

            # Layer 2
            ['layer2.0.conv1.weight', 'layer2.0.bn1.weight', 'layer2.0.bn1.bias', 'layer2.0.conv2.weight', 'layer2.0.bn2.weight', 'layer2.0.bn2.bias', 
             'layer2.0.downsample.0.weight', 'layer2.0.downsample.1.weight', 'layer2.0.downsample.1.bias'],
            ['layer2.1.conv1.weight', 'layer2.1.bn1.weight', 'layer2.1.bn1.bias', 'layer2.1.conv2.weight', 'layer2.1.bn2.weight', 'layer2.1.bn2.bias'],

            # Layer 3
            ['layer3.0.conv1.weight', 'layer3.0.bn1.weight', 'layer3.0.bn1.bias', 'layer3.0.conv2.weight', 'layer3.0.bn2.weight', 'layer3.0.bn2.bias', 
             'layer3.0.downsample.0.weight', 'layer3.0.downsample.1.weight', 'layer3.0.downsample.1.bias'],
            ['layer3.1.conv1.weight', 'layer3.1.bn1.weight', 'layer3.1.bn1.bias', 'layer3.1.conv2.weight', 'layer3.1.bn2.weight', 'layer3.1.bn2.bias'],

            # Layer 4
            ['layer4.0.conv1.weight', 'layer4.0.bn1.weight', 'layer4.0.bn1.bias', 'layer4.0.conv2.weight', 'layer4.0.bn2.weight', 'layer4.0.bn2.bias', 
             'layer4.0.downsample.0.weight', 'layer4.0.downsample.1.weight', 'layer4.0.downsample.1.bias'],
            ['layer4.1.conv1.weight', 'layer4.1.bn1.weight', 'layer4.1.bn1.bias', 'layer4.1.conv2.weight', 'layer4.1.bn2.weight', 'layer4.1.bn2.bias'],

            # 3. 全连接层
            ['fc.weight', 'fc.bias']
        ]

    def _make_layer(self, planes, blocks, stride):
        """创建残差层"""
        downsample = None
        if stride != 1 or self.in_planes != planes * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes * BasicBlock.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * BasicBlock.expansion),
            )

        layers = []
        layers.append(BasicBlock(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * BasicBlock.expansion
        
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes))

        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # 零初始化残差分支的最后一个BN层，加速收敛
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.constant_(m.bn2.weight, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# ============== MobileNetV2 ==============
class InvertedResidual(nn.Module):
    """MobileNetV2的倒残差块（Inverted Residual Block）"""
    
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        
        layers = []
        if expand_ratio != 1:
            # 1x1 扩展卷积（Pointwise expansion）
            layers.append(nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        
        layers.extend([
            # 3x3 深度可分离卷积（Depthwise convolution）
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # 1x1 线性投影卷积（Pointwise linear projection）
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):
    """针对CIFAR-10/100优化的MobileNetV2模型"""
    
    def __init__(self, in_channels=3, out_dim=10, width_mult=1.0):
        """
        初始化MobileNetV2
        
        参数:
            in_channels: 输入通道数（默认3）
            out_dim: 输出维度（分类类别数）
            width_mult: 宽度乘数，用于调整通道数（默认1.0）
        """
        super(MobileNetV2, self).__init__()
        self.width_mult = width_mult
        
        # MobileNetV2的配置：[expand_ratio, out_channels, num_blocks, stride]
        # 针对CIFAR的32x32小图像进行了调整（减少stride）
        self.cfgs = [
            # t, c, n, s
            [1,  16, 1, 1],
            [6,  24, 2, 1],  # 原stride=2改为1，适应小图像
            [6,  32, 3, 2],
            [6,  64, 4, 2],
            [6,  96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        
        # 第一层卷积
        input_channel = int(32 * width_mult)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, input_channel, 3, 1, 1, bias=False),  # stride=1适应小图像
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True)
        )
        
        # 构建倒残差块
        self.layers = self._make_layers(input_channel, width_mult)
        
        # 最后一层卷积
        output_channel = int(1280 * width_mult) if width_mult > 1.0 else 1280
        self.conv_last = nn.Sequential(
            nn.Conv2d(int(320 * width_mult), output_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU6(inplace=True)
        )
        
        # 全局平均池化和分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(output_channel, out_dim),
        )

        # 构建 weight_keys：聚合到 96 通道组，后续高层和分类头保留本地个性化
        self._build_weight_keys()
        
        # 权重初始化
        self._initialize_weights()
    
    def _make_layers(self, input_channel, width_mult):
        """构建倒残差块序列"""
        layers = []
        for t, c, n, s in self.cfgs:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                layers.append(InvertedResidual(input_channel, output_channel, stride, t))
                input_channel = output_channel
        return nn.Sequential(*layers)

    def _named_param_keys(self, module, prefix):
        return [f"{prefix}.{name}" for name, _ in module.named_parameters()]

    def _build_weight_keys(self):
        """
        MobileNetV2 分层参数键：
            L0: conv1
            L1: layers[0]       # 16
            L2: layers[1:3]     # 24
            L3: layers[3:6]     # 32
            L4: layers[6:10]    # 64
            L5: layers[10:13]   # 96
            L6: layers[13:17] + conv_last + classifier
        FedCSOT 中建议 threshold=6，即聚合 L0-L5。
        """
        self.weight_keys = []
        self.weight_keys.append(self._named_param_keys(self.conv1, "conv1"))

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
                group_keys.extend(self._named_param_keys(self.layers[layer_idx], f"layers.{layer_idx}"))
            self.weight_keys.append(group_keys)

        self.weight_keys[-1].extend(self._named_param_keys(self.conv_last, "conv_last"))
        self.weight_keys[-1].extend(self._named_param_keys(self.classifier, "classifier"))
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        输入: (batch_size, 3, 32, 32) - CIFAR-10/100图像
        输出: (batch_size, out_dim) - 分类logits
        """
        x = self.conv1(x)
        x = self.layers(x)
        x = self.conv_last(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_fe_output_channels(self):
        """获取提取器输出通道数（聚合到 layers[10:13] 的 96 通道组）。"""
        return int(96 * self.width_mult)


# ============== DenseNet-121 ==============
class DenseLayer(nn.Module):
    """DenseNet的基本密集层（Bottleneck层）"""
    
    def __init__(self, in_channels, growth_rate, bn_size=4, dropout_rate=0.0):
        """
        参数:
            in_channels: 输入通道数
            growth_rate: 增长率k，每层输出的特征图数量
            bn_size: bottleneck层的扩展因子
            dropout_rate: Dropout率
        """
        super(DenseLayer, self).__init__()
        
        # 1×1卷积（Bottleneck）：压缩通道数
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, bn_size * growth_rate, kernel_size=1, bias=False)
        
        # 3×3卷积：提取特征
        self.bn2 = nn.BatchNorm2d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False)
        
        self.dropout_rate = dropout_rate
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        # Bottleneck: BN-ReLU-Conv(1×1)
        out = self.conv1(self.relu1(self.bn1(x)))
        # BN-ReLU-Conv(3×3)
        out = self.conv2(self.relu2(self.bn2(out)))
        
        if self.dropout_rate > 0:
            out = self.dropout(out)
        
        # 密集连接：拼接输入和输出
        return torch.cat([x, out], 1)


class DenseBlock(nn.Module):
    """DenseNet的密集块，包含多个密集层"""
    
    def __init__(self, num_layers, in_channels, growth_rate, bn_size=4, dropout_rate=0.0):
        super(DenseBlock, self).__init__()
        
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = DenseLayer(
                in_channels + i * growth_rate,  # 每层输入通道数递增
                growth_rate,
                bn_size,
                dropout_rate
            )
            self.layers.append(layer)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Transition(nn.Module):
    """过渡层：连接两个密集块，进行下采样和通道压缩"""
    
    def __init__(self, in_channels, out_channels):
        super(Transition, self).__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(self.relu(self.bn(x)))
        x = self.avgpool(x)
        return x


class DenseNet121(nn.Module):
    """针对CIFAR-10/100优化的DenseNet-121模型"""
    
    def __init__(self, in_channels=3, out_dim=10, growth_rate=32, 
                 block_config=(6, 12, 24, 16), num_init_features=64,
                 bn_size=4, dropout_rate=0.0, compression=0.5):
        """
        初始化DenseNet-121
        
        参数:
            in_channels: 输入通道数（默认3）
            out_dim: 输出维度（分类类别数）
            growth_rate: 增长率k（默认32）
            block_config: 每个密集块的层数（默认(6, 12, 24, 16)对应DenseNet-121）
            num_init_features: 初始卷积层输出通道数（默认64）
            bn_size: Bottleneck扩展因子（默认4）
            dropout_rate: Dropout率（默认0）
            compression: 过渡层压缩因子θ（默认0.5）
        """
        super(DenseNet121, self).__init__()
        
        self.growth_rate = growth_rate
        
        '''
        self.weight_keys = [
            [L1参数], # [conv1.0.weight, conv1.1.weight, ...]
            [L2参数], # [db1.layer0.conv, ..., db1.layer5.conv]
            [L3参数], # [trans1.conv, ..., db2.layer11.conv]
            [L4参数], # [trans2.conv, ..., db3.layer23.conv]
            [L5参数], # [trans3.conv, ..., db4.layer15.conv]
            [L6参数]  # [bn_final.weight, classifier.weight, ...]
        ]
        '''
        # 第一层卷积（针对CIFAR优化：3×3卷积，stride=1，无池化）
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, num_init_features, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_init_features),
            nn.ReLU(inplace=True)
        )
        
        # 构建密集块和过渡层
        self.features = nn.Sequential()
        num_features = num_init_features
        
        for i, num_layers in enumerate(block_config):
            # 添加密集块
            block = DenseBlock(
                num_layers=num_layers,
                in_channels=num_features,
                growth_rate=growth_rate,
                bn_size=bn_size,
                dropout_rate=dropout_rate
            )
            self.features.add_module(f'denseblock{i + 1}', block)
            num_features = num_features + num_layers * growth_rate
            
            # 除最后一个块外，添加过渡层
            if i != len(block_config) - 1:
                out_features = int(num_features * compression)
                trans = Transition(num_features, out_features)
                self.features.add_module(f'transition{i + 1}', trans)
                num_features = out_features
        
        # 最终BN层
        self.bn_final = nn.BatchNorm2d(num_features)
        self.relu_final = nn.ReLU(inplace=True)
        
        # 全局平均池化和分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_features, out_dim)
        
        # 保存最终特征维度
        self.num_features = num_features
        
        # 权重初始化
        self._initialize_weights()

        # 添加全局参数weight_keys (按照 6 层逻辑划分：用于探测特征提取层与分类层的边界)
        self.weight_keys = []

        # L1: 初始卷积 (conv1)
        self.weight_keys.append(['conv1.0.weight', 'conv1.1.weight', 'conv1.1.bias'])

        # L2: Block 1 结束 (DB1)
        db1_keys = []
        for j in range(block_config[0]):
            prefix = f'features.denseblock1.layers.{j}'
            db1_keys.extend([f'{prefix}.bn1.weight', f'{prefix}.bn1.bias', f'{prefix}.conv1.weight',
                             f'{prefix}.bn2.weight', f'{prefix}.bn2.bias', f'{prefix}.conv2.weight'])
        self.weight_keys.append(db1_keys)

        # L3: Block 2 结束 (DB2) - 包含 Transition 1 和整个 DenseBlock 2
        l3_keys = ['features.transition1.bn.weight', 'features.transition1.bn.bias', 'features.transition1.conv.weight']
        for j in range(block_config[1]):
            prefix = f'features.denseblock2.layers.{j}'
            l3_keys.extend([f'{prefix}.bn1.weight', f'{prefix}.bn1.bias', f'{prefix}.conv1.weight',
                            f'{prefix}.bn2.weight', f'{prefix}.bn2.bias', f'{prefix}.conv2.weight'])
        self.weight_keys.append(l3_keys)

        # L4: Block 3 结束 (DB3) - 包含 Transition 2 和整个 DenseBlock 3
        l4_keys = ['features.transition2.bn.weight', 'features.transition2.bn.bias', 'features.transition2.conv.weight']
        for j in range(block_config[2]):
            prefix = f'features.denseblock3.layers.{j}'
            l4_keys.extend([f'{prefix}.bn1.weight', f'{prefix}.bn1.bias', f'{prefix}.conv1.weight',
                            f'{prefix}.bn2.weight', f'{prefix}.bn2.bias', f'{prefix}.conv2.weight'])
        self.weight_keys.append(l4_keys)

        # L5: Block 4 结束 (DB4) - 包含 Transition 3 和整个 DenseBlock 4
        l5_keys = ['features.transition3.bn.weight', 'features.transition3.bn.bias', 'features.transition3.conv.weight']
        for j in range(block_config[3]):
            prefix = f'features.denseblock4.layers.{j}'
            l5_keys.extend([f'{prefix}.bn1.weight', f'{prefix}.bn1.bias', f'{prefix}.conv1.weight',
                            f'{prefix}.bn2.weight', f'{prefix}.bn2.bias', f'{prefix}.conv2.weight'])
        self.weight_keys.append(l5_keys)

        # L6: 最终分类层 (bn_final + GAP + classifier)
        self.weight_keys.append(['bn_final.weight', 'bn_final.bias', 'classifier.weight', 'classifier.bias'])
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        输入: (batch_size, 3, 32, 32) - CIFAR-10/100图像
        输出: (batch_size, out_dim) - 分类logits
        """
        x = self.conv1(x)
        x = self.features(x)
        x = self.relu_final(self.bn_final(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ============== Proxy Feature Extractor ==============
class ProxyResidualBlock(nn.Module):
    """Lightweight residual block used by the proxy extractor."""

    def __init__(self, channels, dropout_rate=0.05):
        super(ProxyResidualBlock, self).__init__()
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


class ProxyFeatureExtractor(nn.Module):
    """
    代理特征提取器：用于提取统一的代理特征，支持异构模型间的知识蒸馏
    
    设计原则：
    1. 轻量级残差CNN结构，参数量远小于主模型
    2. 输出固定维度的特征图，便于跨模型对齐
    3. 逐层下采样提取多尺度语义特征
    4. 残差连接增强表达能力并稳定OT对齐训练
    
    注意：本模块仅包含卷积特征提取逻辑，不包含全局平均池化（GAP），
    GAP 将在后续对齐流程中统一调用
    """
    
    def __init__(self, in_channels=3, ct=384, dropout_rate=0.05):
        """
        参数:
            in_channels: 输入通道数（默认3）
            ct: 输出通道数/FFU数量（默认384）
            dropout_rate: Dropout率，用于减少过拟合（默认0.05）
        """
        super(ProxyFeatureExtractor, self).__init__()
        
        self.ct = ct
        self.dropout_rate = dropout_rate
        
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
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播

        参数:
            x: 输入图像 (batch_size, 3, 32, 32)

        返回:
            特征图 h(x): CIFAR为 (batch_size, ct, 8, 8)，TinyImageNet为 (batch_size, ct, 16, 16)
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        x = self.proj(x)
        return x


# ============== ShuffleNetV2-0.5x ==============
class ShuffleUnit(nn.Module):
    """
    ShuffleNetV2基本单元

    核心操作:
    1. 通道分割 (Channel Split): 将输入通道分成两部分
    2. 深度可分离卷积: 高效的特征提取
    3. 通道打乱 (Channel Shuffle): 增强跨组信息交换

    stride=1: 通道分割 → 一半恒等映射，一半卷积 → 拼接 → 打乱
    stride=2: 两个分支都进行下采样 → 拼接 → 打乱
    """

    def __init__(self, in_channels, out_channels, stride):
        super(ShuffleUnit, self).__init__()
        self.stride = stride

        # 输出通道的一半给每个分支
        branch_channels = out_channels // 2

        if stride == 2:
            # 下采样模式: 两个分支都处理全部输入
            # 分支1: 深度可分离卷积下采样
            self.branch1 = nn.Sequential(
                # 深度卷积 (Depthwise)
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                         padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                # 点卷积 (Pointwise)
                nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True)
            )
            # 分支2: 1x1 → DW 3x3 → 1x1
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=stride,
                         padding=1, groups=branch_channels, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True)
            )
        else:
            # 保持分辨率模式: 通道分割，只处理一半
            self.branch1 = None  # 恒等映射
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels // 2, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1,
                         padding=1, groups=branch_channels, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.Conv2d(branch_channels, branch_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True)
            )

    def forward(self, x):
        if self.stride == 2:
            # 下采样: 两个分支都处理
            out = torch.cat([self.branch1(x), self.branch2(x)], dim=1)
        else:
            # 通道分割: 前一半恒等，后一半卷积
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat([x1, self.branch2(x2)], dim=1)

        # Channel Shuffle
        return self.channel_shuffle(out, groups=2)

    @staticmethod
    def channel_shuffle(x, groups):
        """
        通道打乱操作

        将通道重新排列，使不同组的通道交错排列，
        增强跨组信息交换，这与OT知识转移机制天然协同。

        例如: groups=2, channels=[A1,A2,B1,B2] → [A1,B1,A2,B2]
        """
        batch_size, channels, height, width = x.size()
        channels_per_group = channels // groups

        # reshape: (batch, channels, h, w) → (batch, groups, channels_per_group, h, w)
        x = x.view(batch_size, groups, channels_per_group, height, width)

        # transpose: 交换 groups 和 channels_per_group 维度
        x = x.transpose(1, 2).contiguous()

        # flatten: 恢复原始形状
        x = x.view(batch_size, channels, height, width)

        return x


class ShuffleNetV2(nn.Module):
    """
    ShuffleNetV2-0.5x: 针对异构联邦学习优化的轻量模型

    设计特点:
    1. Channel Shuffle 增强跨通道信息流动，天然适配OT知识转移
    2. 深度可分离卷积，计算高效
    3. 0.5x宽度因子，参数量仅~0.35M
    4. 特征提取层输出96通道，与Proxy(256)比例1:2.7

    结构:
        Conv1 (24ch) → Stage2 (48ch) → Stage3 (96ch) → Stage4 (192ch) → Conv5 → FC
                                         ↑
                              FE输出层 (聚合阈值=3)

    适用场景:
    - IoT设备、边缘计算节点
    - 与ResNet18形成异构互补
    - CIFAR-10/100 和 Tiny-ImageNet
    """

    def __init__(self, in_channels=3, out_dim=10, width_mult=0.5):
        """
        参数:
            in_channels: 输入通道数（默认3）
            out_dim: 输出维度（分类类别数）
            width_mult: 宽度乘数（默认0.5，即0.5x版本）
        """
        super(ShuffleNetV2, self).__init__()

        self.width_mult = width_mult

        # 通道配置 (基于width_mult缩放)
        # 原始1.0x: [24, 116, 232, 464, 1024]
        # 0.5x:     [24, 48, 96, 192, 1024]
        if width_mult == 0.5:
            stages_out_channels = [24, 48, 96, 192, 1024]
        elif width_mult == 1.0:
            stages_out_channels = [24, 116, 232, 464, 1024]
        else:
            # 自定义宽度
            stages_out_channels = [24,
                                   int(48 * width_mult / 0.5),
                                   int(96 * width_mult / 0.5),
                                   int(192 * width_mult / 0.5),
                                   1024]

        self.stages_out_channels = stages_out_channels

        # Stage 1: 初始卷积 (针对CIFAR 32×32优化，stride=1)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, stages_out_channels[0], kernel_size=3,
                     stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stages_out_channels[0]),
            nn.ReLU(inplace=True)
        )
        # 输出: 32×32×24

        # Stage 2: 第一个ShuffleNet阶段
        self.stage2 = self._make_stage(
            in_channels=stages_out_channels[0],
            out_channels=stages_out_channels[1],
            repeat=4,
            stride=2
        )
        # 输出: 16×16×48

        # Stage 3: 第二个ShuffleNet阶段 (FE输出层，96通道)
        self.stage3 = self._make_stage(
            in_channels=stages_out_channels[1],
            out_channels=stages_out_channels[2],
            repeat=8,
            stride=2
        )
        # 输出: 8×8×96 ← 特征提取层输出

        # Stage 4: 第三个ShuffleNet阶段
        self.stage4 = self._make_stage(
            in_channels=stages_out_channels[2],
            out_channels=stages_out_channels[3],
            repeat=4,
            stride=2
        )
        # 输出: 4×4×192

        # Stage 5: 最终卷积
        self.conv5 = nn.Sequential(
            nn.Conv2d(stages_out_channels[3], stages_out_channels[4],
                     kernel_size=1, bias=False),
            nn.BatchNorm2d(stages_out_channels[4]),
            nn.ReLU(inplace=True)
        )
        # 输出: 4×4×1024

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stages_out_channels[4], out_dim)

        # 构建weight_keys (用于联邦聚合的分层键值)
        self._build_weight_keys()

        # 权重初始化
        self._initialize_weights()

    def _make_stage(self, in_channels, out_channels, repeat, stride):
        """
        构建ShuffleNet阶段

        参数:
            in_channels: 输入通道数
            out_channels: 输出通道数
            repeat: 重复次数
            stride: 第一个单元的stride（用于下采样）
        """
        layers = []
        # 第一个单元: 可能进行下采样
        layers.append(ShuffleUnit(in_channels, out_channels, stride=stride))
        # 后续单元: 保持分辨率
        for _ in range(1, repeat):
            layers.append(ShuffleUnit(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _build_weight_keys(self):
        """
        构建分层参数键值，用于联邦学习中的分层聚合

        分层策略:
            L0 (threshold=0): conv1 - 初始卷积
            L1 (threshold=1): stage2 - 第一阶段
            L2 (threshold=2): stage3 - 第二阶段 (96通道，聚合到这里)
            L3 (threshold=3): stage4 - 第三阶段 (不聚合)
            L4 (threshold=4): conv5 + fc - 最终层 (不聚合)
        """
        self.weight_keys = []

        # L0: 初始卷积 conv1
        l0_keys = []
        for name, _ in self.conv1.named_parameters():
            l0_keys.append(f'conv1.{name}')
        self.weight_keys.append(l0_keys)

        # L1: Stage2
        l1_keys = []
        for name, _ in self.stage2.named_parameters():
            l1_keys.append(f'stage2.{name}')
        self.weight_keys.append(l1_keys)

        # L2: Stage3 (FE输出层，聚合阈值threshold=3时聚合到这里)
        l2_keys = []
        for name, _ in self.stage3.named_parameters():
            l2_keys.append(f'stage3.{name}')
        self.weight_keys.append(l2_keys)

        # L3: Stage4 (通常不聚合)
        l3_keys = []
        for name, _ in self.stage4.named_parameters():
            l3_keys.append(f'stage4.{name}')
        self.weight_keys.append(l3_keys)

        # L4: Conv5 + FC (不聚合)
        l4_keys = []
        for name, _ in self.conv5.named_parameters():
            l4_keys.append(f'conv5.{name}')
        l4_keys.extend(['fc.weight', 'fc.bias'])
        self.weight_keys.append(l4_keys)

    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播

        输入: (batch_size, 3, 32, 32) - CIFAR图像
        输出: (batch_size, out_dim) - 分类logits

        特征流:
            32×32×3 → 32×32×24 → 16×16×48 → 8×8×96 → 4×4×192 → 4×4×1024 → out_dim
                                            ↑
                                   FE输出(用于OT对齐)
        """
        x = self.conv1(x)    # 32×32×24
        x = self.stage2(x)   # 16×16×48
        x = self.stage3(x)   # 8×8×96  ← 特征提取层输出
        x = self.stage4(x)   # 4×4×192
        x = self.conv5(x)    # 4×4×1024
        x = self.avgpool(x)  # 1×1×1024
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def get_fe_output_channels(self):
        """获取特征提取层输出通道数 (用于OT对齐)"""
        return self.stages_out_channels[2]  # stage3输出: 96通道


# ============== SqueezeNet-1.1 ==============
class Fire(nn.Module):
    """
    SqueezeNet 的 Fire Module（火焰模块）

    核心思想：先压缩（Squeeze）再扩展（Expand）

    结构:
        Squeeze: 1×1 conv 压缩通道数 → squeeze_planes
        Expand:  并行的 1×1 和 3×3 conv → expand1x1_planes + expand3x3_planes

    这种"沙漏"结构：
    1. Squeeze 层极大减少参数量
    2. Expand 层保持表达能力
    3. 留有"空间"吸收外部知识（OT转移）

    参数流:
        输入(in_planes) → Squeeze(squeeze_planes) → Expand(expand_planes*2) → 输出
    """

    def __init__(self, in_planes, squeeze_planes, expand1x1_planes, expand3x3_planes):
        """
        参数:
            in_planes: 输入通道数
            squeeze_planes: Squeeze层输出通道数（压缩）
            expand1x1_planes: Expand 1×1 分支输出通道数
            expand3x3_planes: Expand 3×3 分支输出通道数
        """
        super(Fire, self).__init__()

        self.in_planes = in_planes
        self.squeeze_planes = squeeze_planes
        self.expand1x1_planes = expand1x1_planes
        self.expand3x3_planes = expand3x3_planes

        # Squeeze Layer: 1×1 卷积压缩通道
        self.squeeze = nn.Conv2d(in_planes, squeeze_planes, kernel_size=1, bias=False)
        self.squeeze_bn = nn.BatchNorm2d(squeeze_planes)
        self.squeeze_activation = nn.ReLU(inplace=True)

        # Expand Layer - 1×1 分支
        self.expand1x1 = nn.Conv2d(squeeze_planes, expand1x1_planes, kernel_size=1, bias=False)
        self.expand1x1_bn = nn.BatchNorm2d(expand1x1_planes)
        self.expand1x1_activation = nn.ReLU(inplace=True)

        # Expand Layer - 3×3 分支
        self.expand3x3 = nn.Conv2d(squeeze_planes, expand3x3_planes, kernel_size=3,
                                   padding=1, bias=False)
        self.expand3x3_bn = nn.BatchNorm2d(expand3x3_planes)
        self.expand3x3_activation = nn.ReLU(inplace=True)

    def forward(self, x):
        # Squeeze: 压缩通道
        x = self.squeeze_activation(self.squeeze_bn(self.squeeze(x)))

        # Expand: 两个分支并行处理后拼接
        out_1x1 = self.expand1x1_activation(self.expand1x1_bn(self.expand1x1(x)))
        out_3x3 = self.expand3x3_activation(self.expand3x3_bn(self.expand3x3(x)))

        # 拼接两个分支的输出
        return torch.cat([out_1x1, out_3x3], dim=1)

    def get_output_channels(self):
        """获取输出通道数"""
        return self.expand1x1_planes + self.expand3x3_planes


class SqueezeNet(nn.Module):
    """
    SqueezeNet-1.1: 针对异构联邦学习优化的极致轻量模型

    设计特点:
    1. Fire Module 的 Squeeze-Expand 结构天然适合 OT 知识转移
       - Squeeze 层的信息瓶颈强制特征压缩
       - Expand 层的冗余通道可吸收外部知识
    2. 参数量仅 ~0.7M（ResNet18 的 6%）
    3. 特征提取层输出 128 通道
    4. 基线精度较低（~58%），提升空间大

    SqueezeNet-1.1 vs 1.0 改进:
    - 将第一层卷积 stride=2 改为 stride=1（CIFAR 适配）
    - 将 Fire 模块重新排列，减少计算量
    - 移除了部分冗余的池化层

    结构 (针对 CIFAR 32×32 优化):
        Conv1 (64ch) → Fire2 → Fire3 → MaxPool →
        Fire4 → Fire5 → MaxPool →
        Fire6 → Fire7 → Fire8 → Fire9 (128ch) →
        Conv10 → GAP → Softmax
                            ↑
               FE输出层 (聚合阈值=3)

    适用场景:
    - 资源极端受限的 MCU 设备
    - 需要最大化知识转移增益的场景
    - CIFAR-10/100 分类任务
    """

    def __init__(self, in_channels=3, out_dim=10, version='1.1'):
        """
        参数:
            in_channels: 输入通道数（默认3）
            out_dim: 输出维度（分类类别数）
            version: SqueezeNet 版本（'1.0' 或 '1.1'）
        """
        super(SqueezeNet, self).__init__()

        self.version = version
        self.out_dim = out_dim

        # SqueezeNet-1.1 配置 (针对 CIFAR 优化)
        # Fire Module 配置: [in, squeeze, expand1x1, expand3x3]
        # 输出通道 = expand1x1 + expand3x3

        # Stage 1: 初始卷积 (针对 CIFAR 32×32，stride=1，无池化)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        # 输出: 32×32×64

        # Stage 2: Fire2 + Fire3 + MaxPool
        self.fire2 = Fire(64, 16, 64, 64)       # 64 → 128
        self.fire3 = Fire(128, 16, 64, 64)      # 128 → 128
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32→16
        # 输出: 16×16×128

        # Stage 3: Fire4 + Fire5 + MaxPool
        self.fire4 = Fire(128, 32, 128, 128)    # 128 → 256
        self.fire5 = Fire(256, 32, 128, 128)    # 256 → 256
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16→8
        # 输出: 8×8×256

        # Stage 4: Fire6 + Fire7 + Fire8 + Fire9 (特征提取层输出)
        self.fire6 = Fire(256, 48, 192, 192)    # 256 → 384
        self.fire7 = Fire(384, 48, 192, 192)    # 384 → 384
        self.fire8 = Fire(384, 64, 256, 256)    # 384 → 512
        self.fire9 = Fire(512, 64, 256, 256)    # 512 → 512
        # 输出: 8×8×512 ← 特征提取层输出

        # Stage 5: 最终卷积 (Dropout + 1×1 Conv 用于分类)
        self.dropout = nn.Dropout(p=0.5)
        self.conv10 = nn.Conv2d(512, out_dim, kernel_size=1, bias=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 构建 weight_keys (用于联邦聚合的分层键值)
        self._build_weight_keys()

        # 权重初始化
        self._initialize_weights()

        # 记录 FE 输出通道数
        self.fe_output_channels = 512

    def _build_weight_keys(self):
        """
        构建分层参数键值，用于联邦学习中的分层聚合

        分层策略 (聚合阈值 threshold=4):
            L0: conv1 - 初始卷积 (64ch)
            L1: fire2 + fire3 + maxpool1 - 第一组Fire (128ch)
            L2: fire4 + fire5 + maxpool2 - 第二组Fire (256ch)
            L3: fire6 + fire7 - 第三组Fire前缀 (384ch) ← FE输出
            L4: fire8 + fire9 + conv10 - 高层语义与分类层 (不聚合)
        """
        self.weight_keys = []

        # L0: 初始卷积 conv1
        l0_keys = []
        for name, _ in self.conv1.named_parameters():
            l0_keys.append(f'conv1.{name}')
        self.weight_keys.append(l0_keys)

        # L1: Fire2 + Fire3 (第一组)
        l1_keys = []
        for name, _ in self.fire2.named_parameters():
            l1_keys.append(f'fire2.{name}')
        for name, _ in self.fire3.named_parameters():
            l1_keys.append(f'fire3.{name}')
        self.weight_keys.append(l1_keys)

        # L2: Fire4 + Fire5 (第二组)
        l2_keys = []
        for name, _ in self.fire4.named_parameters():
            l2_keys.append(f'fire4.{name}')
        for name, _ in self.fire5.named_parameters():
            l2_keys.append(f'fire5.{name}')
        self.weight_keys.append(l2_keys)

        # L3: Fire6 + Fire7 (第三组前缀，FE输出层)
        l3_keys = []
        for name, _ in self.fire6.named_parameters():
            l3_keys.append(f'fire6.{name}')
        for name, _ in self.fire7.named_parameters():
            l3_keys.append(f'fire7.{name}')
        self.weight_keys.append(l3_keys)

        # L4: Fire8 + Fire9 + 分类层 (不聚合)
        l4_keys = []
        for name, _ in self.fire8.named_parameters():
            l4_keys.append(f'fire8.{name}')
        for name, _ in self.fire9.named_parameters():
            l4_keys.append(f'fire9.{name}')
        l4_keys.extend(['conv10.weight', 'conv10.bias'])
        self.weight_keys.append(l4_keys)

    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播

        输入: (batch_size, 3, 32, 32) - CIFAR 图像
        输出: (batch_size, out_dim) - 分类 logits

        特征流:
            32×32×3  → 32×32×64 (conv1)
                     → 32×32×128 (fire2)
                     → 32×32×128 (fire3)
                     → 16×16×128 (maxpool1)
                     → 16×16×256 (fire4)
                     → 16×16×256 (fire5)
                     → 8×8×256 (maxpool2)
                     → 8×8×384 (fire6)
                     → 8×8×384 (fire7)
                     → 8×8×512 (fire8)
                     → 8×8×512 (fire9) ← FE输出
                     → 8×8×out_dim (conv10)
                     → 1×1×out_dim (avgpool)
                     → out_dim (flatten)
        """
        # Stage 1: 初始卷积
        x = self.conv1(x)           # 32×32×64

        # Stage 2: 第一组 Fire + 池化
        x = self.fire2(x)           # 32×32×128
        x = self.fire3(x)           # 32×32×128
        x = self.maxpool1(x)        # 16×16×128

        # Stage 3: 第二组 Fire + 池化
        x = self.fire4(x)           # 16×16×256
        x = self.fire5(x)           # 16×16×256
        x = self.maxpool2(x)        # 8×8×256

        # Stage 4: 第三组 Fire (FE输出)
        x = self.fire6(x)           # 8×8×384
        x = self.fire7(x)           # 8×8×384
        x = self.fire8(x)           # 8×8×512
        x = self.fire9(x)           # 8×8×512 ← 特征提取层输出

        # Stage 5: 分类
        x = self.dropout(x)
        x = self.conv10(x)          # 8×8×out_dim
        x = self.avgpool(x)         # 1×1×out_dim
        x = torch.flatten(x, 1)     # out_dim

        return x

    def get_fe_output_channels(self):
        """获取特征提取层输出通道数 (用于 OT 对齐)"""
        return self.fe_output_channels  # 512 通道

    def extract_features(self, x, return_stage=4):
        """
        提取中间特征（用于 OT 对齐）

        参数:
            x: 输入图像
            return_stage: 返回哪个阶段的特征
                1 - conv1 输出 (64ch)
                2 - fire3 输出 (128ch)
                3 - fire5 输出 (256ch)
                4 - fire9 输出 (512ch) ← 默认
        """
        # Stage 1
        x = self.conv1(x)
        if return_stage == 1:
            return x

        # Stage 2
        x = self.fire2(x)
        x = self.fire3(x)
        x = self.maxpool1(x)
        if return_stage == 2:
            return x

        # Stage 3
        x = self.fire4(x)
        x = self.fire5(x)
        x = self.maxpool2(x)
        if return_stage == 3:
            return x

        # Stage 4 (FE 输出)
        x = self.fire6(x)
        x = self.fire7(x)
        x = self.fire8(x)
        x = self.fire9(x)
        return x
