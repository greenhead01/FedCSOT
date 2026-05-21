import argparse
import copy
import logging
import math
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler  # 混合精度训练
from torch.utils.checkpoint import checkpoint  # Gradient Checkpoint
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, CIFAR100



os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from fedcsot.dataset import TinyImageNet
from fedcsot.models import CNN_1, ResNet18, MobileNetV2, DenseNet121, ProxyFeatureExtractor, ShuffleNetV2, SqueezeNet
from fedcsot.node import BaseNodes
from fedcsot.utils import set_logger, set_seed, str2bool



def evaluate(net, testloader, criteria, device, non_blocking=False):
    """评估模型在测试集上的损失和准确率"""
    net.eval()
    with torch.no_grad():
        total_acc, total_loss, num_batch = 0, 0, 0
        for batch in testloader:
            num_batch += 1
            img, label = tuple(t.to(device, non_blocking=non_blocking) for t in batch)
            pred = net(img)
            total_loss += criteria(pred, label).item()
            total_acc += pred.argmax(1).eq(label).sum().item() / len(label)
    return total_loss / num_batch, total_acc / num_batch


def _create_model(model_name, out_dim, n_kernels=16):
    """根据模型名称创建模型实例"""
    if model_name == "resnet18" or model_name == "resnet18_1.0":
        return ResNet18(out_dim=out_dim, width_mult=1.0)
    elif model_name == "resnet18_0.75":
        return ResNet18(out_dim=out_dim, width_mult=0.75)
    elif model_name == "resnet18_0.5":
        return ResNet18(out_dim=out_dim, width_mult=0.5)
    elif model_name == "cnn1":
        return CNN_1(n_kernels=n_kernels, out_dim=out_dim)
    elif model_name == "mobilenetv2":
        return MobileNetV2(out_dim=out_dim)
    elif model_name == "densenet121":
        return DenseNet121(out_dim=out_dim)
    elif model_name == "shufflenetv2":
        return ShuffleNetV2(out_dim=out_dim, width_mult=0.5)
    elif model_name == "squeezenet":
        return SqueezeNet(out_dim=out_dim, version='1.1')
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def _get_resnet18_width_mult(model_name):
    """Map ResNet18 variant names to channel-width multipliers."""
    if model_name == "resnet18" or model_name == "resnet18_1.0":
        return 1.0
    if model_name == "resnet18_0.75":
        return 0.75
    if model_name == "resnet18_0.5":
        return 0.5
    raise ValueError(f"Unsupported ResNet18 variant: {model_name}")


def _unwrap_model(model):
    """Return the wrapped module when DataParallel is enabled."""
    return model.module if isinstance(model, nn.DataParallel) else model


def _maybe_parallelize(model, device, gpu_ids):
    """Move model to device and enable multi-GPU data parallelism when possible."""
    model = model.to(device)
    if device.type == "cuda" and len(gpu_ids) > 1:
        return nn.DataParallel(model, device_ids=gpu_ids, output_device=gpu_ids[0])
    return model


def _parse_gpu_ids(gpu_ids_arg):
    """Parse gpu ids from '0,1,2' or 'all'."""
    if not torch.cuda.is_available():
        return []

    if gpu_ids_arg is None or str(gpu_ids_arg).strip().lower() == "all":
        return list(range(torch.cuda.device_count()))

    parsed = []
    for chunk in str(gpu_ids_arg).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parsed.append(int(chunk))

    if not parsed:
        return [0]

    seen = set()
    unique_ids = []
    for gpu_id in parsed:
        if gpu_id not in seen:
            unique_ids.append(gpu_id)
            seen.add(gpu_id)

    max_gpu_id = torch.cuda.device_count() - 1
    for gpu_id in unique_ids:
        if gpu_id < 0 or gpu_id > max_gpu_id:
            raise ValueError(f"Invalid gpu id {gpu_id}. Available range: [0, {max_gpu_id}]")

    return unique_ids


def _build_server_public_loader(data_name, data_path, batch_size, pin_memory, num_workers,
                                persistent_workers, prefetch_factor, samples_per_class=0):
    """
    Build a fixed-order server-side public loader from CIFAR test split.

    Args:
        samples_per_class: 每个类别采样的数量，0表示使用全部数据
    """
    if data_name == "cifar10":
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = CIFAR10
        num_classes = 10
    elif data_name == "cifar100":
        norm_mean = [0.5071, 0.4865, 0.4409]
        norm_std = [0.2673, 0.2564, 0.2762]
        data_obj = CIFAR100
        num_classes = 100
    elif data_name == "tinyimagenet":
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = TinyImageNet
        num_classes = 200
    else:
        raise ValueError("choose data_name from ['cifar10', 'cifar100', 'tinyimagenet']")

    transform_val = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ]
    )

    full_dataset = data_obj(
        data_path,
        train=True,
        download=False,
        transform=transform_val,
    )

    # 类别平衡采样
    if samples_per_class > 0:
        # 获取所有标签
        if hasattr(full_dataset, 'targets'):
            labels = np.array(full_dataset.targets)
        else:
            labels = np.array([full_dataset[i][1] for i in range(len(full_dataset))])

        # 按类别分组索引
        class_indices = {c: np.where(labels == c)[0] for c in range(num_classes)}

        # 每个类别采样指定数量
        selected_indices = []
        for c in range(num_classes):
            indices = class_indices[c]
            if len(indices) >= samples_per_class:
                # 固定随机种子确保可复现
                np.random.seed(42 + c)
                sampled = np.random.choice(indices, samples_per_class, replace=False)
            else:
                sampled = indices  # 如果该类样本不足，使用全部
            selected_indices.extend(sampled.tolist())

        # 排序确保顺序一致
        selected_indices = sorted(selected_indices)

        # 创建子集
        public_dataset = torch.utils.data.Subset(full_dataset, selected_indices)

        logging.info(f"Public dataset: {samples_per_class} samples/class × {num_classes} classes = {len(selected_indices)} total")
    else:
        public_dataset = full_dataset
        logging.info(f"Public dataset: using full test set ({len(full_dataset)} samples)")

    loader_params = {
        "batch_size": batch_size,
        "shuffle": False,
        "pin_memory": pin_memory,
        "num_workers": num_workers,
        "drop_last": False,
    }
    if num_workers > 0:
        loader_params["persistent_workers"] = persistent_workers
        loader_params["prefetch_factor"] = prefetch_factor
    
    if samples_per_class > 0:
        return torch.utils.data.DataLoader(public_dataset, **loader_params), selected_indices
    return torch.utils.data.DataLoader(public_dataset, **loader_params), []


def train(nodes, nets, client_model_map, PMs, num_nodes, fraction,
          epochs, current_lr, wd, device, non_blocking=False):
    """
    异构联邦学习本地训练：在已初始化的客户端上执行一轮本地训练和评估。
    
    参数:
        nodes: BaseNodes 对象（已初始化）
        nets: {model_name: nn.Module} 各模型结构的网络实例
        client_model_map: {node_id: model_name} 客户端模型分配
        PMs: {node_id: state_dict} 客户端模型参数
        num_nodes: 客户端总数
        fraction: 每轮参与训练的客户端比例
        epochs: 本地训练轮数
        current_lr: 当前轮的学习率（由外层余弦退火计算）
        wd: 权重衰减
        device: 训练设备
    返回:
        PMs: 更新后的客户端参数字典
        PM_acc: {node_id: accuracy} 各客户端精度
        mean_acc: 所有客户端平均测试精度
    """
    criteria = torch.nn.CrossEntropyLoss()
    PM_acc = {i: 0 for i in range(num_nodes)}

    select_nodes = random.sample(range(num_nodes), int(fraction * num_nodes))
    
    # 本地训练
    for node_id in select_nodes:
        m_name = client_model_map[node_id]
        net = nets[m_name]
        net_base = _unwrap_model(net)
        
        print(f'client id: {node_id} ({m_name}) | 本地训练')
        
        optimizer = torch.optim.SGD(net.parameters(), lr=current_lr, momentum=0.9, weight_decay=wd)
        net_base.load_state_dict(PMs[node_id])
        net.train()

        for _ in range(epochs):
            for batch in nodes.train_loaders[node_id]:
                img, label = tuple(t.to(device, non_blocking=non_blocking) for t in batch)
                optimizer.zero_grad()
                loss = criteria(net(img), label)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_base.parameters(), 50)
                optimizer.step()

            PMs[node_id] = copy.deepcopy(net_base.state_dict())

    # 评估所有客户端
    all_test_loss, all_test_acc = [], []
    for node_id in range(num_nodes):
        m_name = client_model_map[node_id]
        net = nets[m_name]
        _unwrap_model(net).load_state_dict(PMs[node_id])
        loss, acc = evaluate(
            net,
            nodes.test_loaders[node_id],
            criteria,
            device=device,
            non_blocking=non_blocking,
        )
        all_test_loss.append(loss)
        all_test_acc.append(acc)
        PM_acc[node_id] = acc

    mean_loss = round(np.mean(all_test_loss), 4)
    mean_acc = round(np.mean(all_test_acc), 4)
    
    logging.info(f'loss:{mean_loss} | acc:{mean_acc} | lr:{current_lr:.6f}')
    
    return PMs, PM_acc, mean_acc


def split_and_aggregate_hetero_models(PMs, nodes, weight_keys_dict, client_model_map=None):
    """
    真正的异构联邦学习聚合：对不同结构的客户端进行自动分组并聚合。

    参数:
        PMs: 所有客户端的状态字典 {node_id: state_dict}
        nodes: BaseNodes对象
        weight_keys_dict: 不同模型结构对应的分层键值字典 {node_id: weight_keys}
        client_model_map: 客户端模型名称映射，用于区分同架构不同宽度的模型

    返回:
        aggregated_results: 字典，键为模型类型，值为 {aggregated_FE}
        groups: 分组信息字典
    """
    # 1. 自动对客户端按模型结构分组
    groups = {}  # {model_type: [node_ids]}
    for node_id, pm in PMs.items():
        if client_model_map is not None:
            m_type = client_model_map[node_id]
            if m_type.startswith("resnet18"):
                threshold = 6
            elif m_type == "densenet121":
                threshold = 5
            elif m_type == "mobilenetv2":
                threshold = 6
            elif m_type == "shufflenetv2":
                threshold = 3
            elif m_type == "squeezenet":
                threshold = 4
            elif m_type == "cnn1":
                threshold = 2
            else:
                threshold = 0
        else:
            first_pm_keys = pm.keys()
            if "layer4.1.bn2.weight" in first_pm_keys:
                m_type = "resnet18"
                threshold = 6   # 聚合到layer2，保留layer3/layer4/分类头不聚合
            elif "features.denseblock4.layers.15.conv2.weight" in first_pm_keys:
                m_type = "densenet121"
                threshold = 5  # 聚合到L5(transition3+denseblock4)，保留L6(分类头)不聚合
            elif "conv_last.0.weight" in first_pm_keys and "classifier.1.weight" in first_pm_keys:
                m_type = "mobilenetv2"
                threshold = 6  # 聚合到96通道组，保留160/320/conv_last/分类头不聚合
            elif "stage3.0.branch2.0.weight" in first_pm_keys:
                m_type = "shufflenetv2"
                threshold = 3  # 聚合到stage3(96通道)，保留stage4和conv5不聚合
            elif "fire9.squeeze.weight" in first_pm_keys:
                m_type = "squeezenet"
                threshold = 4  # 聚合到fire7，保留fire8/fire9/conv10不聚合
            elif "conv1.weight" in first_pm_keys and "fc3.weight" in first_pm_keys:
                m_type = "cnn1"
                threshold = 2
            else:
                m_type = "unknown"
                threshold = 0
        if m_type.startswith("resnet18"):
            threshold = 6   # 聚合到layer2，保留layer3/layer4/分类头不聚合
            
        if m_type not in groups:
            groups[m_type] = {"nodes": [], "threshold": threshold}
        groups[m_type]["nodes"].append(node_id)

    aggregated_results = {}

    # 2. 针对每一组（同种模型结构）进行聚合
    for m_type, group_info in groups.items():
        node_ids = group_info["nodes"]
        threshold = group_info["threshold"]
        
        logging.info(f"Aggregating group: {m_type} | Clients: {node_ids} | Threshold: {threshold}")

        # 获取该组涉及的所有参数键 (取其中一个客户端的 weight_keys)
        current_weight_keys = weight_keys_dict[node_ids[0]]
        fe_keys = []
        for i in range(min(threshold, len(current_weight_keys))):
            fe_keys.extend(current_weight_keys[i])

        # 执行该组内的加权聚合（按数据量加权）
        data_sizes = {idx: len(nodes.train_loaders[idx].dataset) for idx in node_ids}
        group_aggregated_FE = {}
        total_data = sum(data_sizes.values())

        for key in fe_keys:
            temp_weight = torch.zeros_like(PMs[node_ids[0]][key]).float()
            for idx in node_ids:
                weight = data_sizes[idx] / total_data
                temp_weight += PMs[idx][key].float() * weight
            group_aggregated_FE[key] = temp_weight.to(PMs[node_ids[0]][key].dtype)

        aggregated_results[m_type] = {
            "aggregated_FE": group_aggregated_FE
        }
        
    return aggregated_results, groups


def _get_out_dim(data_name):
    """Map dataset name to classifier output dimension."""
    return {'cifar10': 10, 'cifar100': 100, 'tinyimagenet': 200}[data_name]


def _build_group_fe_model(m_type, out_dim, device):
    """Build a group-specific FE backbone plus its staged submodule view."""
    if m_type.startswith("resnet18"):
        model = ResNet18(
            out_dim=out_dim,
            width_mult=_get_resnet18_width_mult(m_type),
        ).to(device)
        fe_submodules = [
            model.conv1, model.bn1,
            model.layer1[0], model.layer1[1],
            model.layer2[0], model.layer2[1],
            model.layer3[0], model.layer3[1],
            model.layer4[0], model.layer4[1],
        ]
    elif m_type == "densenet121":
        model = DenseNet121(out_dim=out_dim).to(device)
        fe_submodules = list(model.features.children())
    elif m_type == "mobilenetv2":
        model = MobileNetV2(out_dim=out_dim, width_mult=1.0).to(device)
        fe_submodules = [
            model.conv1,
            model.layers[0],
            model.layers[1:3],
            model.layers[3:6],
            model.layers[6:10],
            model.layers[10:13],
            model.layers[13:],
            model.conv_last,
        ]
    elif m_type == "shufflenetv2":
        model = ShuffleNetV2(out_dim=out_dim, width_mult=0.5).to(device)
        fe_submodules = [
            model.conv1,
            model.stage2,
            model.stage3,
            model.stage4,
            model.conv5,
        ]
    elif m_type == "squeezenet":
        model = SqueezeNet(out_dim=out_dim, version='1.1').to(device)
        fe_submodules = [
            model.conv1,
            [model.fire2, model.fire3, model.maxpool1],
            [model.fire4, model.fire5, model.maxpool2],
            [model.fire6, model.fire7],
            [model.fire8, model.fire9, model.conv10],
        ]
    else:
        return None, None

    return model, fe_submodules


def _load_partial_state_dict(model, partial_state_dict):
    """Load a subset state_dict into a full model."""
    current_sd = model.state_dict()
    current_sd.update(partial_state_dict)
    model.load_state_dict(current_sd)


def _forward_group_fe(model, m_type, fe_submodules, split_threshold, x):
    """Run an FE backbone forward only up to the configured split threshold."""
    feat = x
    if m_type.startswith("resnet18"):
        feat = model.relu(model.bn1(model.conv1(feat)))
        for k in range(2, split_threshold):
            feat = fe_submodules[k](feat)
    elif m_type == "densenet121":
        feat = model.conv1(feat)
        for k in range(split_threshold - 1):
            feat = fe_submodules[k](feat)
    elif m_type == "mobilenetv2":
        for k in range(split_threshold):
            feat = fe_submodules[k](feat)
    elif m_type == "shufflenetv2":
        for k in range(split_threshold):
            feat = fe_submodules[k](feat)
    elif m_type == "squeezenet":
        for k in range(split_threshold):
            submodule = fe_submodules[k]
            if isinstance(submodule, list):
                for module in submodule:
                    feat = module(feat)
            else:
                feat = submodule(feat)
    else:
        raise ValueError(f"Unsupported model group for FE forward: {m_type}")

    return feat


def _collect_trainable_fe_params(local_fe_net, m_type, fe_submodules, split_threshold):
    """Collect trainable FE parameters that belong to the aggregated prefix layers."""
    trainable_params = []
    if m_type.startswith("resnet18") or m_type == "shufflenetv2" or m_type == "mobilenetv2":
        for k in range(min(split_threshold, len(fe_submodules))):
            trainable_params += list(fe_submodules[k].parameters())
    elif m_type == "densenet121":
        trainable_params += list(local_fe_net.conv1.parameters())
        for k in range(min(split_threshold - 1, len(fe_submodules))):
            trainable_params += list(fe_submodules[k].parameters())
    elif m_type == "squeezenet":
        for k in range(min(split_threshold, len(fe_submodules))):
            submodule = fe_submodules[k]
            if isinstance(submodule, list):
                for module in submodule:
                    trainable_params += list(module.parameters())
            else:
                trainable_params += list(submodule.parameters())
    else:
        raise ValueError(f"Unsupported model group for FE params: {m_type}")

    return trainable_params


# ============================================================================
# FE融合策略类：封装多种特征提取层融合方案
# ============================================================================
class FEFusionStrategy:
    """
    特征提取层融合策略管理器

    支持三种融合策略：
    - 'accuracy': 基于客户端精度的动态Alpha（方案2）
    - 'divergence': 基于参数变化幅度的自适应融合（方案4）
    - 'ema': EMA动量融合（方案5）

    使用示例:
        fusion = FEFusionStrategy(strategy='accuracy', device='cuda')
        fusion.fuse_client_fe(
            node_id=0,
            current_pm=PMs[0],
            updated_fe=updated_fe_weights,
            alpha_base=0.5,
            client_acc=0.75,
            group_mean_acc=0.70,
            ...
        )
    """

    def __init__(self, strategy='accuracy', device='cuda', **kwargs):
        """
        初始化融合策略

        Args:
            strategy: 融合策略名称 ['accuracy', 'divergence', 'ema', 'combined']
            device: 计算设备
            **kwargs: 策略特定参数
        """
        self.strategy = strategy
        self.device = device

        # EMA状态存储
        self.ema_states = {}

        # 默认超参数
        self.config = {
            # 通用参数
            'alpha_min': 0.01,
            'alpha_max': 0.99,

            # 方案2（精度驱动）参数
            'acc_weight': 0.3,        # 精度因子权重
            'data_weight': 0.2,       # 数据量因子权重
            'base_alpha': 0.1,        # 基础alpha值
            # 方案4（变化幅度）参数
            'div_min_scale': 0.000001,     # 最小缩放因子
            'div_sensitivity': 1.0,   # 对变化的敏感度

            # 方案5（EMA）参数
            'ema_momentum': 0.9,      # EMA动量系数

            # 层级权重（用于combined策略）
            'layer_weights': {
                'conv1': 1.0, 'bn1': 1.0,
                'layer1': 0.8,
                'layer2': 0.6,
                'layer3': 0.4,
                'layer4': 0.2,
            }
        }
        # 更新用户自定义参数
        self.config.update(kwargs)

    def compute_accuracy_alpha(self, client_acc, group_mean_acc, data_ratio, beta_t=1.0, base_alpha=None):
        """
        方案2：基于精度的动态Alpha计算

        核心思想：精度低的客户端需要更多全局知识

        Args:
            client_acc: 客户端当前精度
            group_mean_acc: 组内平均精度
            data_ratio: 客户端数据量占比 (m_i / M_g)
            beta_t: 时间衰减因子
            base_alpha: 基础alpha值（若为None则使用config中的值）

        Returns:
            alpha: 融合系数
        """
        # 精度因子：精度低于平均 → 更高alpha
        if group_mean_acc > 0:
            acc_factor = 1.0 - (client_acc / (group_mean_acc + 1e-8))
            acc_factor = max(-0.5, min(0.5, acc_factor))
        else:
            acc_factor = 0.0

        # 数据量因子：小数据量 → 更高alpha
        d_i = (1.0 - data_ratio) ** 0.5

        # 综合计算
        effective_base_alpha = base_alpha if base_alpha is not None else self.config['base_alpha']
        alpha = (effective_base_alpha +
                 self.config['acc_weight'] * acc_factor +
                 self.config['data_weight'] * d_i)

        alpha = alpha * beta_t
        alpha = max(self.config['alpha_min'], min(self.config['alpha_max'], alpha))

        return alpha

    def compute_divergence_alpha(self, original, updated, base_alpha):
        """
        方案4：基于参数变化幅度的自适应Alpha计算

        核心思想：变化大 → 保守融合；变化小 → 积极融合

        Args:
            original: 本地原始参数 (Tensor)
            updated: 全局更新参数 (Tensor)
            base_alpha: 基础alpha值

        Returns:
            alpha: 自适应融合系数
        """
        # 计算相对变化幅度
        diff = (updated - original).abs()
        relative_diff = diff.mean() / (original.abs().mean() + 1e-8)

        # 变化幅度大 → 降低alpha
        scale = 1.0 - self.config['div_sensitivity'] * relative_diff
        
        # print(f"相对变化幅度: {relative_diff}, 初始缩放系数: {scale}")

        scale = torch.clamp(scale, self.config['div_min_scale'], 1.0).item()

        # print(f"clamp后缩放系数: {scale}")
        
        alpha = base_alpha * scale

        # print(f"计算得到的alpha (base_alpha * scale): {alpha}")

        alpha = max(self.config['alpha_min'], min(self.config['alpha_max'], alpha))

        # print(f"限制范围后的最终alpha: {alpha}")
        
        return alpha

    def apply_ema_fusion(self, node_id, key, target):
        """
        方案5：EMA平滑融合

        核心思想：引入历史状态，平滑融合过程

        Args:
            node_id: 客户端ID
            key: 参数键名
            target: 本轮目标值 (Tensor)

        Returns:
            mixed: EMA平滑后的结果
        """
        if node_id not in self.ema_states:
            self.ema_states[node_id] = {}

        momentum = self.config['ema_momentum']

        if key in self.ema_states[node_id]:
            ema_prev = self.ema_states[node_id][key]
            mixed = momentum * ema_prev + (1 - momentum) * target
        else:
            mixed = target

        # 更新EMA状态
        self.ema_states[node_id][key] = mixed.clone().detach()

        return mixed

    def get_layer_weight(self, key):
        """获取层级权重（用于层级自适应融合）"""
        for layer_name, weight in self.config['layer_weights'].items():
            if key.startswith(layer_name):
                return weight
        return 0.5  # 默认权重

    def fuse_client_fe(self, node_id, current_pm, updated_fe,
                       alpha_base=0.5, beta_t=1.0,
                       client_acc=None, group_mean_acc=None, data_ratio=None,
                       verbose=False):
        """
        主融合方法：根据策略融合客户端FE

        Args:
            node_id: 客户端ID
            current_pm: 客户端当前参数字典
            updated_fe: 全局更新的FE参数字典
            alpha_base: 基础alpha值
            beta_t: 时间衰减因子
            client_acc: 客户端精度（方案2需要）
            group_mean_acc: 组内平均精度（方案2需要）
            data_ratio: 数据量占比（方案2需要）
            verbose: 是否打印详细信息

        Returns:
            updated_pm: 融合后的参数字典
        """
        # 计算基础alpha（方案2：精度驱动）
        if self.strategy in ['accuracy', 'combined']:
            if client_acc is not None and group_mean_acc is not None:
                alpha_base = self.compute_accuracy_alpha(
                    client_acc, group_mean_acc,
                    data_ratio or 0.1, beta_t,
                    base_alpha=alpha_base
                )

        fusion_stats = {'keys': 0, 'avg_alpha': 0.0}

        for key in updated_fe:
            if key not in current_pm:
                continue

            original = current_pm[key].float()
            # 确保 updated_fe 在同一设备
            updated = updated_fe[key].to(original.device).float()

            # 确定当前key的alpha
            alpha = alpha_base

            # 方案4：基于变化幅度调整
            if self.strategy in ['divergence', 'combined']:
                alpha = self.compute_divergence_alpha(original, updated, alpha)

            # 层级权重调整（combined模式）
            if self.strategy == 'combined':
                layer_weight = self.get_layer_weight(key)
                alpha = alpha * layer_weight
                alpha = max(self.config['alpha_min'], min(self.config['alpha_max'], alpha))

            # 线性混合
            mixed = (1.0 - alpha) * original + alpha * updated

            # 方案5：EMA平滑
            if self.strategy in ['ema', 'combined']:
                mixed = self.apply_ema_fusion(node_id, key, mixed)

            current_pm[key] = mixed.to(current_pm[key].dtype)

            fusion_stats['keys'] += 1
            fusion_stats['avg_alpha'] += alpha

        if fusion_stats['keys'] > 0:
            fusion_stats['avg_alpha'] /= fusion_stats['keys']

        if verbose:
            print(f"  [FEFusion] Node {node_id} | Strategy: {self.strategy} | "
                  f"Avg Alpha: {fusion_stats['avg_alpha']:.4f} | Keys: {fusion_stats['keys']}")

        return current_pm, fusion_stats

    def reset_ema_state(self, node_id=None):
        """重置EMA状态"""
        if node_id is None:
            self.ema_states = {}
        elif node_id in self.ema_states:
            del self.ema_states[node_id]

    def get_stats(self):
        """获取融合统计信息"""
        return {
            'strategy': self.strategy,
            'config': self.config,
            'ema_nodes': list(self.ema_states.keys())
        }


class FeatureProjector(nn.Module):
    """
    特征投影模块 (Feature Projector)

    将通道级响应向量投影到紧凑的统一维度隐空间，用于计算 OT 代价矩阵。

    简化版设计（去除注意力机制）:
      - 仅保留 MLP 投影层 W_e
      - 去除 Q/K 投影和注意力计算
      - 直接在隐空间中使用余弦距离构建代价矩阵

    输入:
        response_s: (N, C_s) 源模型各通道在公共数据上的响应矩阵
        response_t: (N, C_t) 代理模型各通道在公共数据上的响应矩阵

    输出:
        embed_s: (C_s, d) 源模型功能嵌入
        embed_t: (C_t, d) 代理模型功能嵌入
    """

    def __init__(self, num_samples, embed_dim=256):
        """
        参数:
            num_samples: 公共数据集样本数 N（响应向量的维度）
            embed_dim:   嵌入维度 d（统一功能表示空间的维度）
        """
        super(FeatureProjector, self).__init__()
        self.embed_dim = embed_dim

        # 多层 MLP 渐进式降维投影（源模型和代理模型共享）
        # N → hidden1 → hidden2 → embed_dim
        hidden1 = min(512, num_samples // 2)  # 第一层隐藏维度
        hidden2 = min(256, hidden1)            # 第二层隐藏维度

        self.W_e = nn.Sequential(
            nn.Linear(num_samples, hidden1, bias=False),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Linear(hidden1, hidden2, bias=False),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Linear(hidden2, embed_dim, bias=False),
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier 均匀初始化"""
        for module in self.W_e:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, response_s, response_t):
        """
        前向传播：计算功能嵌入

        参数:
            response_s: (N, C_s) 源模型响应矩阵
            response_t: (N, C_t) 代理模型响应矩阵

        返回:
            embed_s: (C_s, d) 源模型各通道的功能嵌入
            embed_t: (C_t, d) 代理模型各通道的功能嵌入
        """
        # 转置: (N, C) → (C, N)，使每行成为一个通道的响应向量
        F_s = response_s.t()  # (C_s, N)
        F_t = response_t.t()  # (C_t, N)

        # 统一维度投影  f̃_i = W_e · f_i
        # W_e 由源模型和代理模型共享，确保映射到同一功能空间
        embed_s = self.W_e(F_s)  # (C_s, N) → (C_s, d)
        embed_t = self.W_e(F_t)  # (C_t, N) → (C_t, d)

        return embed_s, embed_t


def compute_ot_align_loss(embed_s, embed_t, P, use_vector=True):
    """
    OT 引导的特征级功能对齐损失（向量空间版本）
    
    改进版：直接在统一维度投影的嵌入空间上计算对齐损失
    
    L_{OT-align} = Σ_{j=1}^{C_t} || embed_t_j - Σ_{i=1}^{C_s} C_t * P_{i,j}^* embed_s_i ||_2^2
    
    参数:
        embed_s: (C_s, d) 源模型各通道的功能嵌入（经过W_e投影）
        embed_t: (C_t, d) 代理模型各通道的功能嵌入（经过W_e投影）
        P:       (C_s, C_t) OT 知识转移矩阵
        use_vector: bool，若True使用嵌入向量；若False回退到标量模式
    
    返回:
        loss: 标量损失值
    
    原理:
        在特征层共享的统一维度空间中进行对齐，避免GAP导致的信息损失。
        每个源通道i的嵌入embed_s_i通过权重P_ij分配到各目标通道j。
        由于P的列边缘为1/C_t，参考嵌入使用C_t * P_ij恢复加权平均尺度。
    """
    target_channels = embed_t.shape[0]

    if not use_vector:
        # 回退到标量模式（原始实现）
        reference = target_channels * torch.matmul(embed_s, P)  # (C_s) @ (C_s, C_t) = (C_t)
        loss = torch.mean((embed_t - reference) ** 2)
        return loss
    
    # 向量模式（新推荐）
    # embed_s: (C_s, d), P: (C_s, C_t) → reference: (C_t, d)
    # 对于目标通道j，其参考嵌入为: ref_j = Σ_i C_t * P_ij * embed_s_i
    reference = target_channels * torch.matmul(P.t(), embed_s)  # (C_t, C_s) @ (C_s, d) = (C_t, d)
    
    # 计算对齐损失: L = ||embed_t - reference||_F^2 / C_t
    # 在d维嵌入空间上计算每个通道的对齐误差
    loss = torch.mean(torch.sum((embed_t - reference) ** 2, dim=1))  # 平均d维距离
    
    return loss


def compute_ot_align_loss_scalar_only(f_s, f_t, P):
    """
    OT 引导的特征级功能对齐损失（标量模式，保留用于兼容性）
    
    L_{OT-align} = Σ_{j=1}^{C_t} || f̂_j^t - Σ_{i=1}^{C_s} C_t * P_{i,j}^* f_i^s ||_2^2
    
    参数:
        f_s: (batch, C_s) 源模型各通道的响应（经过 GAP）
        f_t: (batch, C_t) 代理模型各通道的响应（经过映射器适配）
        P:   (C_s, C_t) OT 知识转移矩阵
    
    返回:
        loss: 标量损失值
    """
    # 对每个目标通道 j 计算参考值: ref_j = Σ_{i=1}^{C_s} C_t * P_{i,j} * f_i^s
    # f_s: (batch, C_s), P: (C_s, C_t)
    # 参考值: (batch, C_s) @ (C_s, C_t) = (batch, C_t)
    target_channels = f_t.shape[1]
    reference = target_channels * torch.matmul(f_s, P)  # (batch, C_t)
    
    # 计算对齐损失: Σ_j || f_j^t - ref_j ||_2^2
    loss = torch.mean(torch.sum((f_t - reference) ** 2, dim=1))
    
    return loss


def cosine_cost_matrix(embed_s, embed_t):
    """Build cosine-distance OT cost matrix: C_ij = 1 - cos(embed_s_i, embed_t_j)."""
    embed_s = F.normalize(embed_s.float(), p=2, dim=1, eps=1e-12)
    embed_t = F.normalize(embed_t.float(), p=2, dim=1, eps=1e-12)
    return (1.0 - torch.matmul(embed_s, embed_t.t())).clamp(min=0.0, max=2.0)


def sinkhorn_entropy_ot(C, mu, nu, lam=0.1, max_iter=100, tol=1e-6):
    """
    标准熵正则化最优传输求解器（Sinkhorn 算法）

    求解: P* = argmin_{P ∈ Π(μ,ν)} <C, P> - λH(P)

    其中 H(P) = -Σ_{i,j} P_{i,j} log P_{i,j} 是信息熵。

    熵正则化的作用:
        - λ → 0: 硬分配（稀疏P，仅连接代价最小的通道对）
        - λ → ∞: 均匀分配（P接近均匀矩阵）
        - λ 适中: 柔性分配（主要权重集中在代价小的位置，同时保留余地）

    参数:
        C:   (C_s, C_t) 功能对齐代价矩阵，C_{i,j} = 1 - cos(embed_s_i, embed_t_j)
        mu:  (C_s,) 源模型边缘分布（行和约束），通常为均匀分布 1/C_s
        nu:  (C_t,) 目标模型边缘分布（列和约束），通常为均匀分布 1/C_t
        lam: 熵正则系数 λ（控制分配平滑度的"温度参数"）
             推荐值: 0.05 ~ 0.2，根据数据异质性调整
        max_iter: Sinkhorn 最大迭代次数
        tol: 收敛阈值

    返回:
        P:   (C_s, C_t) 最优知识转移矩阵
    """
    # 统一转换为 FP32，避免混合精度训练中的类型不匹配
    C = C.float()
    mu = mu.float()
    nu = nu.float()

    # 代价矩阵归一化（数值稳定性）
    # 避免 C 值过大导致 exp(-C/λ) 下溢为0
    C_normalized = C / (C.max() + 1e-10)  # 归一化到 [0, 1]

    # 计算 Gibbs 核: K = exp(-C/λ)
    # 这是标准熵正则化 OT 的核心（不引入注意力先验）
    K = torch.exp(-C_normalized / lam)

    # 数值稳定性：防止 K 全为0
    K = torch.clamp(K, min=1e-10)

    # 初始化对偶变量
    u = torch.ones_like(mu)
    v = torch.ones_like(nu)

    # Sinkhorn-Knopp 迭代
    for _ in range(max_iter):
        u_prev = u.clone()

        # 交替投影
        u = mu / (K @ v + 1e-10)
        v = nu / (K.t() @ u + 1e-10)

        # 检查收敛
        if torch.max(torch.abs(u - u_prev)) < tol:
            break

    # 恢复最优传输计划: P = diag(u) @ K @ diag(v)
    P = torch.diag(u) @ K @ torch.diag(v)

    return P


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Federated Learning Experiment")

    # 数据集参数
    parser.add_argument("--data-name", type=str, default="cifar100", choices=['cifar10', 'cifar100', 'tinyimagenet'])
    parser.add_argument("--data-path", type=str, default="../data")
    parser.add_argument("--public-batch-size", type=int, default=64,
                        help="batch size for server-side public CIFAR test loader")
    parser.add_argument("--public-num-workers", type=int, default=4,
                        help="number of workers for server-side public CIFAR test loader")
    parser.add_argument("--public-samples-per-class", type=int, default=25,
                        help="每个类别采样的公共数据数量，设为0使用全部数据。CIFAR10有10类，100表示总共1000张图片")
    parser.add_argument("--num-nodes", type=int, default=100)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--use-dirichlet", type=str2bool, default=True)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)

    # 训练参数
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-2, help="initial learning rate")
    parser.add_argument("--lr-min", type=float, default=1e-4, help="minimum learning rate for cosine annealing")
    parser.add_argument("--wd", type=float, default=1e-3)
    parser.add_argument("--nkernels", type=int, default=16)
    parser.add_argument("--proxy-ct", type=int, default=256,
                        help="output channels of the proxy extractor")
    parser.add_argument("--model-names", type=str, nargs='+', default=["resnet18", "mobilenetv2", "shufflenetv2", "squeezenet"],
                        choices=["resnet18", "resnet18_1.0", "resnet18_0.75", "resnet18_0.5",
                                 "cnn1", "mobilenetv2", "densenet121", "shufflenetv2", "squeezenet"],
                        help="模型结构列表，客户端按 node_id %% len(model_names) 分配")

    # 通用参数
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu-ids", type=str, default="all",
                        help="comma-separated GPU ids (e.g., 0,1,2) or 'all'")
    parser.add_argument("--pin-memory", type=str2bool, default=True,
                        help="enable pinned host memory in dataloaders")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="number of dataloader worker processes")
    parser.add_argument("--persistent-workers", type=str2bool, default=True,
                        help="keep dataloader workers alive between epochs")
    parser.add_argument("--prefetch-factor", type=int, default=2,
                        help="number of batches prefetched per worker")
    parser.add_argument("--save-path", type=str, default="outputs")
    parser.add_argument("--save-every", type=int, default=100, help="save checkpoint every N rounds")
    parser.add_argument("--num-rounds", type=int, default=500, help="number of outer FL aggregation rounds")
    parser.add_argument("--seed", type=int, default=3407)

    # FE融合策略参数
    parser.add_argument("--fusion-strategy", type=str, default="divergence",
                        choices=["accuracy", "divergence", "ema", "combined", "fixed"],
                        help="FE fusion strategy: accuracy(方案2), divergence(方案4), ema(方案5), combined(综合), fixed(固定alpha)")
    parser.add_argument("--fusion-alpha", type=float, default=1,
                        help="base alpha for FE fusion (used in fixed strategy)")
    parser.add_argument("--fusion-alpha-min", type=float, default=0.000000001,
                        help="minimum alpha for adaptive fusion")
    parser.add_argument("--fusion-alpha-max", type=float, default=1,
                        help="maximum alpha for adaptive fusion")
    parser.add_argument("--fusion-ema-momentum", type=float, default=0.9,
                        help="EMA momentum for ema/combined strategy")

    # OT (最优传输) 参数
    parser.add_argument("--ot-lambda", type=float, default=0.1,
                        help="熵正则系数λ，控制OT传输计划的平滑程度。"
                             "推荐值: 0.05(更精确) ~ 0.2(更平滑)。"
                             "异构/Non-IID程度高时建议增大此值。")

    args = parser.parse_args()
    
    set_logger()
    set_seed(args.seed)
    if torch.cuda.is_available():
        gpu_ids = _parse_gpu_ids(args.gpu_ids)
        if not gpu_ids:
            gpu_ids = [args.gpu]
        primary_gpu = gpu_ids[0]
        torch.cuda.set_device(primary_gpu)
        device = torch.device(f"cuda:{primary_gpu}")
        logging.info(f"Using CUDA device(s): {gpu_ids} | primary: cuda:{primary_gpu}")
    else:
        gpu_ids = []
        device = torch.device("cpu")
        logging.info("CUDA not available, fallback to CPU")

    non_blocking_transfer = bool(device.type == "cuda" and args.pin_memory)

    # 根据数据集设置每个节点的类别数
    classes_per_node = {'cifar10': 2, 'cifar100': 10, 'tinyimagenet': 20}[args.data_name]

    # ========================================================================
    # 一次性初始化（不参与外层循环）
    # ========================================================================
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.enabled = True

    server_public_loader, public_indices = _build_server_public_loader(
        data_name=args.data_name,
        data_path=args.data_path,
        batch_size=args.public_batch_size,
        pin_memory=args.pin_memory,
        num_workers=args.public_num_workers,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
        samples_per_class=args.public_samples_per_class,
    )
    logging.info(
        "Server public data ready | size=%d | batch_size=%d | num_workers=%d | shuffle=False",
        len(server_public_loader.dataset),
        args.public_batch_size,
        args.public_num_workers,
    )

    # 初始化客户端节点（按 Dirichlet 分布划分数据，全局只做一次）
    nodes_obj = BaseNodes(args.data_name, args.data_path, args.num_nodes,
                          classes_per_node=classes_per_node,
                          batch_size=args.batch_size, use_dirichlet=args.use_dirichlet,
                          dirichlet_alpha=args.dirichlet_alpha,
                          pin_memory=args.pin_memory,
                          num_workers=args.num_workers,
                          persistent_workers=args.persistent_workers,
                          prefetch_factor=args.prefetch_factor,
                          public_indices=public_indices)

    logging.info(
        "DataLoader config | batch_size=%d, num_workers=%d, pin_memory=%s, persistent_workers=%s, prefetch_factor=%d",
        args.batch_size,
        args.num_workers,
        args.pin_memory,
        args.persistent_workers,
        args.prefetch_factor,
    )

    # 根据数据集确定输出维度
    out_dim = _get_out_dim(args.data_name)

    # 按取余方式为每个客户端分配模型结构（全局只做一次）
    client_model_map = {}
    for i in range(args.num_nodes):
        client_model_map[i] = args.model_names[i % len(args.model_names)]

    # 为每种模型结构创建一个网络实例（全局只做一次）
    nets = {}
    for m_name in args.model_names:
        if m_name not in nets:
            base_model = _create_model(m_name, out_dim, args.nkernels)
            nets[m_name] = _maybe_parallelize(base_model, device, gpu_ids)

    # 初始化客户端模型参数（全局只做一次）
    PMs = {}
    for i in range(args.num_nodes):
        m_name = client_model_map[i]
        PMs[i] = copy.deepcopy(_unwrap_model(nets[m_name]).state_dict())

    # 构建 per-client 的 weight_keys 字典（全局只做一次）
    weight_keys_dict = {}
    for i in range(args.num_nodes):
        m_name = client_model_map[i]
        weight_keys_dict[i] = _unwrap_model(nets[m_name]).weight_keys

    # 打印分配信息
    print(f"Data: {args.data_name} | 异构模型结构: {args.model_names}")
    for m_name in args.model_names:
        assigned = [i for i, m in client_model_map.items() if m == m_name]
        print(f"  {m_name}: 客户端 {assigned}")

    proxy_extractors = {}
    
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    res_file = output_dir / "fedcsot_results.txt"
    with open(res_file, "w", encoding="utf-8") as f:
        f.write("Round\tacc\n")

    # ========================================================================
    # 初始化FE融合策略
    # ========================================================================
    fe_fusion = FEFusionStrategy(
        strategy=args.fusion_strategy,
        device=device,
        alpha_min=args.fusion_alpha_min,
        alpha_max=args.fusion_alpha_max,
        ema_momentum=args.fusion_ema_momentum,
        base_alpha=args.fusion_alpha,
    )
    logging.info(f"FE Fusion Strategy: {args.fusion_strategy} | "
                 f"Alpha Range: [{args.fusion_alpha_min}, {args.fusion_alpha_max}]")

    # ========================================================================
    # 外层联邦学习迭代循环
    # ========================================================================
    for fl_round in range(args.num_rounds):
        print(f"\n{'='*70}")
        print(f"     联邦学习外层迭代 Round {fl_round + 1}/{args.num_rounds}")
        print(f"{'='*70}\n")

        # 余弦退火学习率衰减（按外层迭代轮次计算）
        current_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (
            1 + math.cos(math.pi * fl_round / args.num_rounds))
        logging.info(f'Round {fl_round + 1}/{args.num_rounds} | lr: {current_lr:.6f}')

        # 本地训练（数据划分、模型分配已在循环外完成）
        PMs, PM_acc, mean_acc = train(
            nodes=nodes_obj,
            nets=nets,
            client_model_map=client_model_map,
            PMs=PMs,
            num_nodes=args.num_nodes,
            fraction=args.fraction,
            epochs=args.epochs,
            current_lr=current_lr,
            wd=args.wd,
            device=device,
            non_blocking=non_blocking_transfer,
        )

        with open(res_file, "a", encoding="utf-8") as f:
            f.write(f"{fl_round}\t{mean_acc:.4f}\n")


        # 执行异构联邦学习聚合，获取每种结构各自的聚合结果及分组信息
        aggregated_results, groups = split_and_aggregate_hetero_models(
            PMs,
            nodes_obj,
            weight_keys_dict=weight_keys_dict,
            client_model_map=client_model_map,
        )

        print(f"--- 异构分层聚合结果 ---")
        for m_type, result in aggregated_results.items():
            print(f"模型结构: {m_type}")
            print(f"  - 组内客户端: {groups[m_type]['nodes']}")
            print(f"  - 特征层聚合参数 (FE) 包含键数: {len(result['aggregated_FE'])}")


        # 为每一个组初始化/复用代理特征提取器 (ProxyFeatureExtractor)
        for m_type, result in aggregated_results.items():
            if m_type not in proxy_extractors:
                logging.info(f"Initializing ProxyFeatureExtractor for {m_type}")
                proxy_model = _maybe_parallelize(
                    ProxyFeatureExtractor(in_channels=3, ct=args.proxy_ct),
                    device,
                    gpu_ids,
                )
                proxy_extractors[m_type] = {
                    "model": proxy_model
                }
            else:
                logging.info(f"Reusing ProxyFeatureExtractor for {m_type}")

        print(f"已为 {len(proxy_extractors)} 种异构模型结构配置了代理特征中心。")



        # 计算各组在服务器公共数据集上的响应向量
        # 包含：1. 聚合特征层(FE)的响应 f_s  2. 代理特征提取器(Proxy)的响应 f_t
        logging.info("Calculating response vectors for functional alignment...")

        for m_type, p_info in proxy_extractors.items():
            proxy_net = p_info["model"]
            agg_fe_weights = aggregated_results[m_type]["aggregated_FE"]
            split_threshold = groups[m_type]["threshold"] # 获取该模型对应的阈值

            temp_net, fe_submodules = _build_group_fe_model(m_type, out_dim, device)
            if temp_net is None:
                continue

            # 加载聚合权重
            _load_partial_state_dict(temp_net, agg_fe_weights)
            temp_net.eval()
            proxy_net.eval()

            all_fe_responses = []    # 源模型响应 f_s
            all_proxy_responses = [] # 代理模型响应 f_t

            with torch.no_grad():
                for batch in server_public_loader:
                    img, _ = tuple(t.to(device, non_blocking=non_blocking_transfer) for t in batch)

                    feat = _forward_group_fe(
                        temp_net,
                        m_type,
                        fe_submodules,
                        split_threshold,
                        img,
                    )

                    # 执行 GAP 得到标量响应
                    f_s = torch.mean(feat, dim=(2, 3))
                    all_fe_responses.append(f_s)

                    # B. 获取代理提取器的响应
                    f_t_map = proxy_net(img)
                    f_t = torch.mean(f_t_map, dim=(2, 3))
                    all_proxy_responses.append(f_t)

            # 合并所有 batch 得到响应矩阵 (N_samples, C)
            p_info["fe_response_matrix"] = torch.cat(all_fe_responses, dim=0)    # f_i^s
            p_info["proxy_response_matrix"] = torch.cat(all_proxy_responses, dim=0) # f_j^t

            logging.info(f"Group {m_type}: Response matrices calculated. Shape: {p_info['fe_response_matrix'].shape}")

        print(f"--- 响应向量计算完成 ---")


        # ========================================================================
        # 构建特征投影模块，计算功能嵌入（用于OT代价矩阵）
        #
        # 简化版设计（标准熵正则化OT）：
        #   - 使用共享 FeatureProjector 学习统一功能嵌入
        #   - 直接在隐空间中使用余弦距离构建代价矩阵
        #   - 不需要注意力先验矩阵 A
        # ========================================================================
        logging.info("Computing feature embeddings for OT cost matrix...")

        for m_type, p_info in proxy_extractors.items():
            fe_resp = p_info["fe_response_matrix"]       # (N, C_s)
            proxy_resp = p_info["proxy_response_matrix"] # (N, C_t)

            N = fe_resp.shape[0]   # 公共数据集样本数
            C_s = fe_resp.shape[1] # 源模型通道数
            C_t = proxy_resp.shape[1] # 代理模型通道数

            logging.info(f"Group {m_type}: N={N}, C_s={C_s}, C_t={C_t}")

            # 特征投影模块按模型组跨轮次复用，避免每轮随机重置
            # 若公共样本数发生变化（W_e输入维度依赖N），再退化为重建
            prev_num_samples = p_info.get("projector_num_samples", None)
            if "projector_module" in p_info and prev_num_samples == N:
                projector = p_info["projector_module"]
            else:
                if "projector_module" in p_info and prev_num_samples != N:
                    logging.info(
                        "Group %s: public sample size changed (%s -> %s), reinitializing projector",
                        m_type,
                        prev_num_samples,
                        N,
                    )
                projector = FeatureProjector(
                    num_samples=N,
                    embed_dim=1024,   # d: 统一功能嵌入维度
                ).to(device)

            # 前向计算功能嵌入
            embed_s, embed_t = projector(
                fe_resp.to(device),
                proxy_resp.to(device)
            )

            # 存储到 proxy_extractors 字典中，供后续 OT 求解使用
            p_info["projector_module"] = projector    # 可学习模块（仅含 W_e）
            p_info["projector_num_samples"] = N
            p_info["embed_s"] = embed_s               # (C_s, d) 源模型功能嵌入
            p_info["embed_t"] = embed_t               # (C_t, d) 代理模型功能嵌入

            print(f"\nGroup {m_type}:")
            print(f"  功能嵌入: embed_s={embed_s.shape}, embed_t={embed_t.shape}")
            print(f"  embed_s 统计: mean={embed_s.mean().item():.4f}, std={embed_s.std().item():.4f}")

        print(f"\n--- 特征嵌入计算完成 ---")


        # ========================================================================
        # 使用标准熵正则化最优传输（Entropy-Regularized OT）计算知识转移矩阵 P
        #
        # 目标函数:
        #   P* = argmin_{P ∈ Π(μ,ν)} <C, P> - λH(P)
        #
        # 其中:
        #   - C_{i,j} = ‖embed_s_i - embed_t_j‖_2^2  隐空间功能距离
        #   - H(P) = -Σ P log P  信息熵（用于柔性分配）
        #   - μ_i = 1/C_s, ν_j = 1/C_t  均匀边缘分布
        #   - λ 控制分配平滑度（由 --ot-lambda 参数指定）
        # ========================================================================
        logging.info("Computing Optimal Transport matrices for knowledge transfer...")
        logging.info(f"  OT entropy regularization λ = {args.ot_lambda}")

        for m_type, p_info in proxy_extractors.items():
            embed_s = p_info["embed_s"]      # (C_s, d) 源模型功能嵌入
            embed_t = p_info["embed_t"]      # (C_t, d) 代理模型功能嵌入

            C_s = embed_s.shape[0]
            C_t = embed_t.shape[0]

            # 计算功能对齐代价矩阵 C_{i,j} = 1 - cos(embed_s_i, embed_t_j)
            cost_matrix = cosine_cost_matrix(embed_s, embed_t)  # (C_s, C_t)

            # 定义均匀边缘分布
            mu = torch.ones(C_s, device=device) / C_s  # 源模型边缘
            nu = torch.ones(C_t, device=device) / C_t  # 目标模型边缘

            # 求解标准熵正则化 OT 问题
            P = sinkhorn_entropy_ot(
                C=cost_matrix,
                mu=mu,
                nu=nu,
                lam=args.ot_lambda,
                max_iter=100,
                tol=1e-6
            )

            # 存储知识转移矩阵
            p_info["transport_matrix"] = P  # (C_s, C_t)
            p_info["cost_matrix"] = cost_matrix

            # 验证约束满足情况
            row_sum_err = torch.abs(P.sum(dim=1) - mu).max().item()
            col_sum_err = torch.abs(P.sum(dim=0) - nu).max().item()
            total_mass = P.sum().item()

            print(f"\nGroup {m_type}:")
            print(f"  知识转移矩阵 P: shape={P.shape}")
            print(f"  P 统计: min={P.min().item():.6f}, max={P.max().item():.6f}, sum={total_mass:.4f}")
            print(f"  约束误差: 行和={row_sum_err:.2e}, 列和={col_sum_err:.2e}")
            print(f"  代价矩阵 C: mean={cost_matrix.mean().item():.4f}, max={cost_matrix.max().item():.4f}")

        print(f"\n--- 知识转移矩阵 P 计算完成 ---")


        # ========================================================================
        # OT 引导的特征级功能对齐损失构建与联合训练
        # 对应论文 Section 3: OT 引导的特征级功能对齐损失（知识迁移）
        # 
        # 总损失: L = L_{OT-align}
        # L_{OT-align} = E_{x ~ D_pub} Σ_j || f̂_j^t - Σ_i P_{i,j}^* f_i^s ||_2^2
        # ========================================================================
        logging.info("Building OT-guided feature alignment training...")

        # 正向对齐超参数
        align_lr = 1e-3          # 对齐训练学习率
        align_epochs = 10        # 对齐训练轮数

        for m_type, p_info in proxy_extractors.items():
            print(f"\n=== 开始对齐训练: {m_type} ===")

            proxy_net = p_info["model"]  # 代理特征提取器
            P = p_info["transport_matrix"].detach().to(device)  # 固定的 OT 矩阵

            C_s = P.shape[0]  # 源模型通道数
            C_t = P.shape[1]  # 代理模型通道数

            # 正向阶段联合优化 proxy_net + projector（特征投影模块）
            projector = p_info["projector_module"]
            optimizer = torch.optim.Adam(
                list(proxy_net.parameters()) + list(projector.parameters()),
                lr=align_lr,
            )

            # ============ 混合精度训练初始化 ============
            scaler = GradScaler()
            # ==========================================

            # 训练循环
            proxy_net.train()
            projector.train()

            for epoch in range(align_epochs):
                # 纯向量更新：每个 epoch 基于当前 proxy 响应构图并只反传一次
                all_proxy_responses_current = []

                # ============ 混合精度前向传播 ============
                for batch in server_public_loader:
                    img, _ = tuple(t.to(device, non_blocking=non_blocking_transfer) for t in batch)

                    with autocast():  # 自动混合精度
                        f_t_map = proxy_net(img)
                        f_t = torch.mean(f_t_map, dim=(2, 3))

                    all_proxy_responses_current.append(f_t.float())  # 转回FP32存储
                # =========================================

                proxy_resp_current = torch.cat(all_proxy_responses_current, dim=0)  # (N, C_t)
                fe_resp_fixed = p_info["fe_response_matrix"].to(device)  # (N, C_s)

                # ============ 混合精度计算嵌入和损失 ============
                with autocast():
                    embed_s_current, embed_t_current = projector(
                        fe_resp_fixed,
                        proxy_resp_current,
                    )

                # 使用当前 epoch 的嵌入重新求解 OT 矩阵（标准熵正则化）
                with torch.no_grad():
                    cost_current = cosine_cost_matrix(
                        embed_s_current.detach(),
                        embed_t_current.detach(),
                    )
                    mu_current = torch.ones(C_s, device=device) / C_s
                    nu_current = torch.ones(C_t, device=device) / C_t
                    P_epoch = sinkhorn_entropy_ot(
                        C=cost_current,
                        mu=mu_current,
                        nu=nu_current,
                        lam=args.ot_lambda,
                        max_iter=100,
                        tol=1e-6,
                    ).detach()

                with autocast():
                    loss_align_vec = compute_ot_align_loss(
                        embed_s=embed_s_current,
                        embed_t=embed_t_current,
                        P=P_epoch,
                        use_vector=True,
                    )
                    loss = loss_align_vec
                # =============================================

                # ============ 混合精度反向传播 ============
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)  # 在梯度裁剪前unscale
                torch.nn.utils.clip_grad_norm_(
                    list(proxy_net.parameters()) + list(projector.parameters()),
                    max_norm=10.0,
                )
                scaler.step(optimizer)
                scaler.update()
                # =========================================

                # 持久化本 epoch 的最新 OT 状态，供后续阶段使用
                p_info["transport_matrix"] = P_epoch
                p_info["embed_s"] = embed_s_current.detach()
                p_info["embed_t"] = embed_t_current.detach()

                avg_align = loss_align_vec.item()
                logging.info(f"  Epoch {epoch+1}/{align_epochs} | L_align: {avg_align:.4f}")

            print(f"--- {m_type} 对齐训练完成 ---")

            # ============ 显存释放优化 ============
            # 立即释放正向对齐的临时对象，避免多组模型累积占用显存
            del optimizer        # 优化器对象

            # 强制GPU显存回收
            torch.cuda.empty_cache()

            # 显存状态监控（用于验证优化效果）
            if torch.cuda.is_available():
                allocated_mb = torch.cuda.memory_allocated() / 1024**2
                reserved_mb = torch.cuda.memory_reserved() / 1024**2
                print(f"      [显存释放] 已分配: {allocated_mb:.2f} MB | 已预留: {reserved_mb:.2f} MB")
            # ======================================

        print(f"\n=== 所有模型组 OT 对齐训练完成 ===")


        # ========================================================================
        # 模拟服务器端聚合代理特征提取器
        #
        # 所有模型组的 ProxyFeatureExtractor 结构相同，可通过 FedAvg 风格聚合
        # 聚合权重按各组客户端训练数据量加权
        # ========================================================================
        logging.info("Aggregating proxy feature extractors at server side...")

        # 1. 收集各组的 proxy_net 参数和组内训练数据量作为权重
        proxy_state_dicts = {}
        group_data_sizes = {}

        for m_type, p_info in proxy_extractors.items():
            proxy_net = p_info["model"]
            node_ids = groups[m_type]["nodes"]

            # 计算该组客户端训练数据总量作为权重
            group_data_size = sum(len(nodes_obj.train_loaders[nid].dataset) for nid in node_ids)

            proxy_state_dicts[m_type] = _unwrap_model(proxy_net).state_dict()
            group_data_sizes[m_type] = group_data_size

            logging.info(f"  Group {m_type}: clients={node_ids}, data_size={group_data_size}")

        total_data_size = sum(group_data_sizes.values())

        # 2. 按组内训练数据量归一化加权聚合所有 proxy_net 的参数
        aggregated_proxy_state = {}

        # 获取参数键（所有 proxy_net 结构相同）
        first_m_type = list(proxy_state_dicts.keys())[0]
        param_keys = proxy_state_dicts[first_m_type].keys()

        for key in param_keys:
            aggregated_proxy_state[key] = torch.zeros_like(
                proxy_state_dicts[first_m_type][key], dtype=torch.float32
            )

            for m_type, state_dict in proxy_state_dicts.items():
                weight = group_data_sizes[m_type] / total_data_size if total_data_size > 0 else 1.0 / len(proxy_state_dicts)
                aggregated_proxy_state[key] += weight * state_dict[key].float()

            # 恢复原始数据类型
            aggregated_proxy_state[key] = aggregated_proxy_state[key].to(
                proxy_state_dicts[first_m_type][key].dtype
            )

        # 3. 创建全局聚合的代理特征提取器
        global_proxy = ProxyFeatureExtractor(in_channels=3, ct=args.proxy_ct).to(device)
        global_proxy.load_state_dict(aggregated_proxy_state)
        global_proxy.eval()

        print(f"\n=== 服务器端代理特征提取器聚合完成 ===")
        print(f"  参与聚合的模型组数: {len(proxy_state_dicts)}")
        print(f"  聚合权重分配 (按组内训练数据量):")
        for m_type, data_size in group_data_sizes.items():
            weight = data_size / total_data_size if total_data_size > 0 else 1.0 / len(proxy_state_dicts)
            print(f"    - {m_type}: data_size={data_size}, weight={weight:.4f}")
        print(f"  全局代理模型参数量: {sum(p.numel() for p in global_proxy.parameters()):,}")



        # ========================================================================
        # 将聚合后的代理特征提取器分发给各模型组
        #
        # 模拟联邦学习中服务器→客户端的下行通信过程
        # ========================================================================
        logging.info("Distributing aggregated proxy to model groups...")

        distributed_proxies = {}  # {m_type: proxy_model}

        for m_type, p_info in proxy_extractors.items():
            # 1. 更新该组的 proxy_net 参数（模拟下载全局模型）
            _unwrap_model(p_info["model"]).load_state_dict(aggregated_proxy_state)

            # 2. 为每个组创建独立的 proxy 副本
            local_proxy = ProxyFeatureExtractor(in_channels=3, ct=args.proxy_ct).to(device)
            local_proxy.load_state_dict(aggregated_proxy_state)
            local_proxy.eval()

            distributed_proxies[m_type] = local_proxy

            logging.info(f"  → Group {m_type}: 已接收聚合代理模型")

        # 打印分发摘要
        print(f"\n=== 代理特征提取器分发完成 ===")
        print(f"  分发目标模型组数: {len(distributed_proxies)}")
        for m_type in distributed_proxies:
            print(f"    {m_type}: Proxy ✓ (已接收)")


        # ========================================================================
        # 反向知识转移：聚合Proxy → 组内聚合FE
        # 
        # 目的：将全局代理特征提取器中融合的跨组知识反向传递给各组的特征提取层
        # 
        # 知识流动路径：
        #   组A_FE → Proxy_A ─┐
        #                     ├→ Global_Proxy ─→ 组A_FE (反向传递)
        #   组B_FE → Proxy_B ─┘               ─→ 组B_FE (反向传递)
        # ========================================================================
        logging.info("Starting reverse knowledge transfer: Global Proxy → Local FE...")

        # 反向对齐超参数
        reverse_align_lr = 5e-4       # 略微增大学习率以加速收敛
        reverse_align_epochs = 10     # 增加训练轮数

        updated_fe_weights = {}  # {m_type: updated_fe_state_dict}

        for m_type, p_info in proxy_extractors.items():
            print(f"\n=== 开始反向知识转移: {m_type} ===")

            # 1. 获取全局聚合的代理特征提取器（作为 source，冻结）
            global_proxy_net = distributed_proxies[m_type]
            global_proxy_net.eval()
            for param in global_proxy_net.parameters():
                param.requires_grad = False

            # 2. 重建组内聚合的FE（作为 target，可训练）
            agg_fe_weights = aggregated_results[m_type]["aggregated_FE"]
            split_threshold = groups[m_type]["threshold"]

            local_fe_net, fe_submodules = _build_group_fe_model(m_type, out_dim, device)
            if local_fe_net is None:
                continue

            # 加载组内聚合的FE权重
            _load_partial_state_dict(local_fe_net, agg_fe_weights)

            # 3. 简化版反向更新：只更新 local_fe_net
            C_t = args.proxy_ct  # 全局Proxy通道数
            C_s = p_info["fe_response_matrix"].shape[1]  # 本地FE通道数

            # 4. 反向OT所需的基础信息
            # ========================================================================
            # 反向OT将在拿到"更新后的"嵌入后重新求解：
            # 源 = GlobalProxy (C_t), 目标 = Local FE (C_s)
            # ========================================================================
            logging.info("  P_reverse 计算方式: 每个epoch基于当前嵌入动态重算")

            # 5. 设置优化器 - 可训练参数为按阈值分层后的特征提取层参数
            # 即 agg_fe_weights 中涉及的所有层
            trainable_params = _collect_trainable_fe_params(
                local_fe_net,
                m_type,
                fe_submodules,
                split_threshold,
            )

            # 6. 反向对齐训练循环
            local_fe_net.train()
            embedding_projector = p_info.get("projector_module")  # 复用正向已更新的投影模块
            if embedding_projector is None:
                logging.info("  警告：projector_module 不可用，跳过该组反向向量对齐")
                continue

            # 反向阶段也更新 projector 参数
            optimizer = torch.optim.Adam(
                trainable_params + list(embedding_projector.parameters()),
                lr=reverse_align_lr,
            )

            # ============ 混合精度训练初始化 ============
            scaler = GradScaler()
            # ==========================================

            # ============ 定义Gradient Checkpoint前向函数 ============
            # 为每种模型类型定义可checkpoint的前向函数
            def forward_fe_checkpoint(x):
                """
                Gradient Checkpoint包装的FE前向传播
                输入: x (batch, 3, H, W)
                输出: f_s (batch, C_s) - GAP后的响应向量
                """
                feat = _forward_group_fe(
                    local_fe_net,
                    m_type,
                    fe_submodules,
                    split_threshold,
                    x,
                )
                return torch.mean(feat, dim=(2, 3))
            # ========================================================

            embedding_projector.train()
            for param in embedding_projector.parameters():
                param.requires_grad = True

            # 固定 source 侧公共响应：global_proxy_net 冻结，因此该响应在反向阶段不变
            with torch.no_grad():
                all_proxy_responses_fixed = []
                for batch in server_public_loader:
                    img, _ = batch
                    img = img.to(device, non_blocking=non_blocking_transfer)
                    f_t_map = global_proxy_net(img)
                    f_t = torch.mean(f_t_map, dim=(2, 3))
                    all_proxy_responses_fixed.append(f_t)
                proxy_response_fixed = torch.cat(all_proxy_responses_fixed, dim=0)  # (N, C_t)

            for epoch in range(reverse_align_epochs):
                # 与正向一致：每个 epoch 汇总公共数据响应，计算一次向量损失并更新一次
                all_fe_responses_epoch = []

                # ============ 混合精度 + Gradient Checkpoint前向传播 ============
                for batch in server_public_loader:
                    img, _ = batch
                    img = img.to(device, non_blocking=non_blocking_transfer)

                    # ✅ 使用Gradient Checkpoint + 混合精度
                    # 前向传播时不保存中间激活值，反向传播时重新计算
                    with autocast():  # 混合精度
                        f_s_epoch = checkpoint(
                            forward_fe_checkpoint,
                            img
                            # 注：use_reentrant参数需要PyTorch 1.11+，旧版本不支持
                        )

                    all_fe_responses_epoch.append(f_s_epoch.float())  # 转回FP32存储
                # ===============================================================

                fe_response_epoch = torch.cat(all_fe_responses_epoch, dim=0)  # (N, C_s)

                # ============ 混合精度计算嵌入和损失 ============
                # projector 输入语义: (source_s, target_t)，此处传入 (FE, Proxy)
                # 得到 embed_fe (C_s,d), embed_proxy (C_t,d)
                with autocast():
                    embed_fe_epoch, embed_proxy_epoch = embedding_projector(
                        fe_response_epoch,
                        proxy_response_fixed,
                    )

                # 每个 epoch 动态重算反向 OT：source=proxy(C_t), target=FE(C_s)
                # 使用标准熵正则化 OT（不需要注意力先验）
                with torch.no_grad():
                    C_reverse_epoch = cosine_cost_matrix(embed_proxy_epoch, embed_fe_epoch)  # (C_t, C_s)
                    mu_reverse = torch.ones(C_t, device=device) / C_t
                    nu_reverse = torch.ones(C_s, device=device) / C_s
                    P_reverse_epoch = sinkhorn_entropy_ot(
                        C=C_reverse_epoch,
                        mu=mu_reverse,
                        nu=nu_reverse,
                        lam=args.ot_lambda,
                        max_iter=100,
                        tol=1e-6,
                    ).detach()

                with autocast():
                    # 反向方向：source=proxy, target=FE, P=(C_t,C_s)
                    loss_reverse_vec = compute_ot_align_loss(
                        embed_s=embed_proxy_epoch,
                        embed_t=embed_fe_epoch,
                        P=P_reverse_epoch,
                        use_vector=True,
                    )
                    loss = loss_reverse_vec
                # =============================================

                # ============ 混合精度反向传播 ============
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)  # 在梯度裁剪前unscale
                torch.nn.utils.clip_grad_norm_(
                    trainable_params + list(embedding_projector.parameters()),
                    max_norm=5.0,
                )
                scaler.step(optimizer)
                scaler.update()
                # =========================================

                avg_loss = loss_reverse_vec.item()
                if epoch == 0:
                    logging.info(
                        f"  P_reverse shape: {P_reverse_epoch.shape}, row_sum_mean: {P_reverse_epoch.sum(dim=1).mean().item():.4f}"
                    )
                logging.info(f"  Epoch {epoch+1}/{reverse_align_epochs} | L_reverse: {avg_loss:.4f}")

            # 7. 保存更新后的FE权重
            updated_fe_weights[m_type] = {k: v.clone() for k, v in local_fe_net.state_dict().items() if k in agg_fe_weights}

            print(f"--- {m_type} 反向知识转移完成 ---")

            # ============ 显存释放优化 ============
            # 立即释放大型网络对象，避免多组模型累积占用显存
            del local_fe_net
            del fe_submodules

            # 强制GPU显存回收
            torch.cuda.empty_cache()

            # 显存状态监控（用于验证优化效果）
            if torch.cuda.is_available():
                allocated_mb = torch.cuda.memory_allocated() / 1024**2
                reserved_mb = torch.cuda.memory_reserved() / 1024**2
                print(f"      [显存释放] 已分配: {allocated_mb:.2f} MB | 已预留: {reserved_mb:.2f} MB")
            # ======================================

        print(f"\n=== 所有模型组反向知识转移完成 ===")


        # ========================================================================
        # 将更新后的FE分发给组内各个客户端（使用FEFusionStrategy）
        #
        # 支持的融合策略:
        #   - 'accuracy': 基于客户端精度的动态Alpha（方案2）
        #   - 'divergence': 基于参数变化幅度的自适应融合（方案4）
        #   - 'ema': EMA动量融合（方案5）
        #   - 'combined': 综合以上三种策略
        #   - 'fixed': 使用固定的alpha值
        # ========================================================================
        logging.info("Distributing updated FE to all clients within each group...")
        logging.info(f"  Using fusion strategy: {args.fusion_strategy}")

        # 通信轮次衰减（分段余弦）
        t = fl_round + 1
        T = args.num_rounds
        tau_ratio = 0.3  # 预热期比例
        tau = int(tau_ratio * T)
        if t <= tau:
            beta_t = 1.0
        else:
            denom = max(1, T - tau)
            beta_t = 0.5 * (1.0 + math.cos(math.pi * (t - tau) / denom))

        logging.info(f"  时间衰减因子: t={t}/{T}, tau={tau}, beta_t={beta_t:.4f}")

        for m_type, group_info in groups.items():
            node_ids = group_info["nodes"]
            updated_fe = updated_fe_weights.get(m_type, None)

            if updated_fe is None:
                continue

            # 组内总数据量和平均精度
            group_total = sum(len(nodes_obj.train_loaders[idx].dataset) for idx in node_ids)
            group_mean_acc = np.mean([PM_acc.get(nid, 0.0) for nid in node_ids])

            fusion_stats_list = []

            for node_id in node_ids:
                # 计算数据量占比
                m_i = len(nodes_obj.train_loaders[node_id].dataset)
                data_ratio = m_i / max(1, group_total)

                # 获取客户端精度
                client_acc = PM_acc.get(node_id, 0.0)

                # 使用FEFusionStrategy进行融合
                if args.fusion_strategy == 'fixed':
                    # 固定alpha策略：直接使用命令行指定的alpha
                    current_pm = PMs[node_id]
                    for key in updated_fe:
                        if key in current_pm:
                            original = current_pm[key].float()
                            updated_val = updated_fe[key].float()
                            mixed = (1.0 - args.fusion_alpha) * original + args.fusion_alpha * updated_val
                            current_pm[key] = mixed.to(current_pm[key].dtype)
                    PMs[node_id] = current_pm
                    fusion_stats = {'avg_alpha': args.fusion_alpha, 'keys': len(updated_fe)}
                else:
                    # 使用自适应融合策略
                    PMs[node_id], fusion_stats = fe_fusion.fuse_client_fe(
                        node_id=node_id,
                        current_pm=PMs[node_id],
                        updated_fe=updated_fe,
                        alpha_base=args.fusion_alpha,
                        beta_t=beta_t,
                        client_acc=client_acc,
                        group_mean_acc=group_mean_acc,
                        data_ratio=data_ratio,
                        verbose=False
                    )

                fusion_stats_list.append(fusion_stats['avg_alpha'])

                print(f"客户端 {node_id} | 本地精度: {client_acc:.4f} | "
                      f"融合Alpha: {fusion_stats['avg_alpha']:.4f} | 策略: {args.fusion_strategy}")

            if fusion_stats_list:
                logging.info(
                    f"  {m_type}: alpha统计 min={min(fusion_stats_list):.4f}, "
                    f"mean={np.mean(fusion_stats_list):.4f}, max={max(fusion_stats_list):.4f}"
                )
            logging.info(f"  {m_type}: 已将更新后的FE分发给客户端 {node_ids}")

        print(f"\n=== FE 分发完成，进入下一轮本地训练 ===")
        
'''完整流程回顾:
      1. 本地训练(更新后的FE): 各客户端在本地数据上训练 + 评估
      2. 组内聚合: 同构客户端的FE按数据量加权聚合
      3. 正向对齐: 聚合FE → Proxy (通过OT矩阵P引导)
      4. Proxy聚合: 服务器按组内训练数据量加权聚合各组的Proxy
      5. Proxy分发: 全局Proxy下发至各模型组
      6. 反向对齐: Global Proxy → 组内FE (跨组知识融合)
      7. FE分发: 更新后的FE分发给组内所有客户端
      8. 下一轮本地训练: 客户端使用更新后的FE进行下一轮训练
'''
