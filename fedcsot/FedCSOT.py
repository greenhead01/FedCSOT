import argparse
import copy
import logging
import math
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.checkpoint import checkpoint
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, CIFAR100


from fedcsot.dataset import TinyImageNet
from fedcsot.models import ResNet18, MobileNetV2, ProxyExtractor, ShuffleNetV2, SqueezeNet
from fedcsot.node import BaseNodes
from fedcsot.utils import set_logger, set_seed, str2bool



def evaluate(net, testloader, criteria, device, non_blocking=False):
    """Evaluate a model on a test loader."""
    net.eval()
    with torch.no_grad():
        total_acc, total_loss, num_batch = 0, 0, 0
        for batch in testloader:
            num_batch += 1
            img, label = tuple(t.to(device, non_blocking=non_blocking) for t in batch)
            pred = net(img)
            total_loss += criteria(pred, label).item()
            total_acc += pred.argmax(1).eq(label).sum().item() / len(label)
    if num_batch == 0:
        return 0.0, 0.0
    return total_loss / num_batch, total_acc / num_batch


def _create_model(model_name, out_dim):
    """Create a model instance by architecture name."""
    if model_name == "resnet18_1.0":
        return ResNet18(out_dim=out_dim, width_mult=1.0)
    elif model_name == "resnet18_0.75":
        return ResNet18(out_dim=out_dim, width_mult=0.75)
    elif model_name == "resnet18_0.5":
        return ResNet18(out_dim=out_dim, width_mult=0.5)
    elif model_name == "mobilenetv2":
        return MobileNetV2(out_dim=out_dim)
    elif model_name == "shufflenetv2":
        return ShuffleNetV2(out_dim=out_dim, width_mult=0.5)
    elif model_name == "squeezenet":
        return SqueezeNet(out_dim=out_dim, version='1.1')
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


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
    Build a fixed-order server-side public loader from the training split.

    Args:
        samples_per_class: samples selected per class; 0 uses all data.
    """
    if data_name == "cifar10":
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = CIFAR10
        num_classes = 10
        download = True
    elif data_name == "cifar100":
        norm_mean = [0.5071, 0.4865, 0.4409]
        norm_std = [0.2673, 0.2564, 0.2762]
        data_obj = CIFAR100
        num_classes = 100
        download = True
    elif data_name == "tinyimagenet":
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = TinyImageNet
        num_classes = 200
        download = False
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
        download=download,
        transform=transform_val,
    )

    if samples_per_class > 0:
        if hasattr(full_dataset, 'targets'):
            labels = np.array(full_dataset.targets)
        else:
            labels = np.array([full_dataset[i][1] for i in range(len(full_dataset))])

        class_indices = {c: np.where(labels == c)[0] for c in range(num_classes)}

        selected_indices = []
        for c in range(num_classes):
            indices = class_indices[c]
            if len(indices) >= samples_per_class:
                np.random.seed(42 + c)
                sampled = np.random.choice(indices, samples_per_class, replace=False)
            else:
                sampled = indices
            selected_indices.extend(sampled.tolist())

        selected_indices = sorted(selected_indices)

        public_dataset = torch.utils.data.Subset(full_dataset, selected_indices)

        logging.info(f"Public dataset: {samples_per_class} samples/class x {num_classes} classes = {len(selected_indices)} total")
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
    Run one local training and evaluation round for heterogeneous clients.

    Returns:
        PMs: updated client model states.
        mean_acc: average client test accuracy.
    """
    criteria = torch.nn.CrossEntropyLoss()

    select_nodes = random.sample(range(num_nodes), int(fraction * num_nodes))
    
    for node_id in select_nodes:
        m_name = client_model_map[node_id]
        net = nets[m_name]
        net_base = _unwrap_model(net)
        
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

    mean_loss = round(np.mean(all_test_loss), 4)
    mean_acc = round(np.mean(all_test_acc), 4)
    
    logging.info("Local training | loss=%.4f | acc=%.4f | lr=%.6f", mean_loss, mean_acc, current_lr)
    
    return PMs, mean_acc


def split_and_aggregate_hetero_models(PMs, nodes, weight_keys_dict, client_model_map=None):
    """Group clients by architecture and aggregate their FE parameters."""
    thresholds = {
        "mobilenetv2": 6,
        "shufflenetv2": 3,
        "squeezenet": 4,
    }

    groups = {}
    for node_id, pm in PMs.items():
        if client_model_map is not None:
            m_type = client_model_map[node_id]
        else:
            keys = pm.keys()
            if "layer4.1.bn2.weight" in keys:
                m_type = "resnet18_1.0"
            elif "conv_last.0.weight" in keys and "classifier.1.weight" in keys:
                m_type = "mobilenetv2"
            elif "stage3.0.branch2.0.weight" in keys:
                m_type = "shufflenetv2"
            elif "fire9.squeeze.weight" in keys:
                m_type = "squeezenet"
            else:
                m_type = "unknown"

        threshold = 6 if m_type.startswith("resnet18") else thresholds.get(m_type, 0)
        groups.setdefault(m_type, {"nodes": [], "threshold": threshold})
        groups[m_type]["nodes"].append(node_id)

    aggregated_results = {}
    for m_type, group_info in groups.items():
        node_ids = group_info["nodes"]
        threshold = group_info["threshold"]
        logging.info("Aggregating %s | clients=%d | threshold=%s", m_type, len(node_ids), threshold)

        current_weight_keys = weight_keys_dict[node_ids[0]]
        fe_keys = []
        for i in range(min(threshold, len(current_weight_keys))):
            fe_keys.extend(current_weight_keys[i])

        data_sizes = {idx: len(nodes.train_loaders[idx].dataset) for idx in node_ids}
        total_data = sum(data_sizes.values())
        group_aggregated_FE = {}

        for key in fe_keys:
            temp_weight = torch.zeros_like(PMs[node_ids[0]][key]).float()
            for idx in node_ids:
                weight = data_sizes[idx] / total_data if total_data > 0 else 1.0 / len(node_ids)
                temp_weight += PMs[idx][key].float() * weight
            group_aggregated_FE[key] = temp_weight.to(PMs[node_ids[0]][key].dtype)

        aggregated_results[m_type] = {"aggregated_FE": group_aggregated_FE}

    return aggregated_results, groups


def _get_out_dim(data_name):
    """Map dataset name to classifier output dimension."""
    return {'cifar10': 10, 'cifar100': 100, 'tinyimagenet': 200}[data_name]


def _build_group_fe_model(m_type, out_dim, device):
    """Build a group-specific FE backbone plus its staged submodule view."""
    if m_type.startswith("resnet18"):
        model = ResNet18(
            out_dim=out_dim,
            width_mult=float(m_type.split("_")[1]),
        ).to(device)
        fe_submodules = [
            model.conv1, model.bn1,
            model.layer1[0], model.layer1[1],
            model.layer2[0], model.layer2[1],
            model.layer3[0], model.layer3[1],
            model.layer4[0], model.layer4[1],
        ]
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
class DivergenceFusion:
    """Fuse client feature-extractor parameters with divergence-adaptive alpha."""

    def __init__(self, device='cuda', alpha_min=1e-9, alpha_max=1.0,
                 div_min_scale=1e-6, div_sensitivity=1.0):
        self.device = device
        self.config = {
            'alpha_min': alpha_min,
            'alpha_max': alpha_max,
            'div_min_scale': div_min_scale,
            'div_sensitivity': div_sensitivity,
        }

    def compute_divergence_alpha(self, original, updated, base_alpha):
        diff = (updated - original).abs()
        relative_diff = diff.mean() / (original.abs().mean() + 1e-8)
        scale = 1.0 - self.config['div_sensitivity'] * relative_diff
        scale = torch.clamp(scale, self.config['div_min_scale'], 1.0).item()
        alpha = base_alpha * scale
        return max(self.config['alpha_min'], min(self.config['alpha_max'], alpha))

    def fuse_client_fe(self, current_pm, updated_fe, alpha_base=0.5):
        fusion_stats = {'keys': 0, 'avg_alpha': 0.0}

        for key in updated_fe:
            if key not in current_pm:
                continue

            original = current_pm[key].float()
            updated = updated_fe[key].to(original.device).float()
            alpha = self.compute_divergence_alpha(original, updated, alpha_base)
            mixed = (1.0 - alpha) * original + alpha * updated
            current_pm[key] = mixed.to(current_pm[key].dtype)

            fusion_stats['keys'] += 1
            fusion_stats['avg_alpha'] += alpha

        if fusion_stats['keys'] > 0:
            fusion_stats['avg_alpha'] /= fusion_stats['keys']

        return current_pm, fusion_stats

class FeatureProjector(nn.Module):
    """Project channel-response vectors into a shared embedding space."""

    def __init__(self, num_samples, embed_dim=256):
        super(FeatureProjector, self).__init__()
        self.embed_dim = embed_dim

        hidden1 = min(512, num_samples // 2)
        hidden2 = min(256, hidden1)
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
        for module in self.W_e:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, response_s, response_t):
        F_s = response_s.t()
        F_t = response_t.t()
        embed_s = self.W_e(F_s)
        embed_t = self.W_e(F_t)
        return embed_s, embed_t


def compute_ot_align_loss(embed_s, embed_t, P):
    """Compute OT-guided channel alignment loss in the projected embedding space."""
    target_channels = embed_t.shape[0]
    reference = target_channels * torch.matmul(P.t(), embed_s)
    return torch.mean(torch.sum((embed_t - reference) ** 2, dim=1))


def cosine_cost_matrix(embed_s, embed_t):
    """Build cosine-distance OT cost matrix: C_ij = 1 - cos(embed_s_i, embed_t_j)."""
    embed_s = F.normalize(embed_s.float(), p=2, dim=1, eps=1e-12)
    embed_t = F.normalize(embed_t.float(), p=2, dim=1, eps=1e-12)
    return (1.0 - torch.matmul(embed_s, embed_t.t())).clamp(min=0.0, max=2.0)


def sinkhorn_entropy_ot(C, mu, nu, lam=0.1, max_iter=100, tol=1e-6):
    """Solve entropy-regularized OT with Sinkhorn iterations."""
    C = C.float()
    mu = mu.float()
    nu = nu.float()

    C_normalized = C / (C.max() + 1e-10)

    K = torch.exp(-C_normalized / lam)

    K = torch.clamp(K, min=1e-10)

    u = torch.ones_like(mu)
    v = torch.ones_like(nu)

    for _ in range(max_iter):
        u_prev = u.clone()

        u = mu / (K @ v + 1e-10)
        v = nu / (K.t() @ u + 1e-10)

        if torch.max(torch.abs(u - u_prev)) < tol:
            break

    P = torch.diag(u) @ K @ torch.diag(v)

    return P


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Federated Learning Experiment")

    parser.add_argument("--data-name", type=str, default="cifar100",
                        choices=['cifar10', 'cifar100', 'tinyimagenet'])
    parser.add_argument("--data-path", type=str, default="./data")
    parser.add_argument("--public-batch-size", type=int, default=64,
                        help="batch size for the server public loader")
    parser.add_argument("--public-num-workers", type=int, default=4,
                        help="number of workers for the server public loader")
    parser.add_argument("--public-samples-per-class", type=int, default=20,
                        help="public samples per class; set 0 to use all public data")
    parser.add_argument("--num-nodes", type=int, default=50)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-2, help="initial learning rate")
    parser.add_argument("--lr-min", type=float, default=1e-4,
                        help="minimum learning rate for cosine annealing")
    parser.add_argument("--wd", type=float, default=1e-3)
    parser.add_argument("--proxy-ct", type=int, default=256,
                        help="output channels of the proxy extractor")
    parser.add_argument("--model-names", type=str, nargs='+',
                        default=["resnet18_1.0", "resnet18_0.75", "resnet18_0.5",
                                 "mobilenetv2", "shufflenetv2", "squeezenet"],
                        choices=["resnet18_1.0", "resnet18_0.75", "resnet18_0.5",
                                 "mobilenetv2", "shufflenetv2", "squeezenet"],
                        help="model architectures assigned by node_id modulo the list length")

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu-ids", type=str, default="all",
                        help="comma-separated GPU ids or 'all'")
    parser.add_argument("--pin-memory", type=str2bool, default=True,
                        help="enable pinned host memory in dataloaders")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="number of dataloader worker processes")
    parser.add_argument("--persistent-workers", type=str2bool, default=True,
                        help="keep dataloader workers alive between epochs")
    parser.add_argument("--prefetch-factor", type=int, default=2,
                        help="number of batches prefetched per worker")
    parser.add_argument("--num-rounds", type=int, default=500,
                        help="number of outer FL aggregation rounds")
    parser.add_argument("--seed", type=int, default=3407)

    parser.add_argument("--fusion-alpha", type=float, default=1.0,
                        help="base alpha for divergence-based FE fusion")
    parser.add_argument("--fusion-alpha-min", type=float, default=1e-9,
                        help="minimum alpha for divergence-based fusion")
    parser.add_argument("--fusion-alpha-max", type=float, default=1.0,
                        help="maximum alpha for divergence-based fusion")

    parser.add_argument("--ot-lambda", type=float, default=0.1,
                        help="entropy regularization coefficient for Sinkhorn OT")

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

    nodes_obj = BaseNodes(args.data_name, args.data_path, args.num_nodes,
                          batch_size=args.batch_size,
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

    out_dim = _get_out_dim(args.data_name)

    client_model_map = {}
    for i in range(args.num_nodes):
        client_model_map[i] = args.model_names[i % len(args.model_names)]

    nets = {}
    for m_name in args.model_names:
        if m_name not in nets:
            base_model = _create_model(m_name, out_dim)
            nets[m_name] = _maybe_parallelize(base_model, device, gpu_ids)

    PMs = {}
    for i in range(args.num_nodes):
        m_name = client_model_map[i]
        PMs[i] = copy.deepcopy(_unwrap_model(nets[m_name]).state_dict())

    weight_keys_dict = {}
    for i in range(args.num_nodes):
        m_name = client_model_map[i]
        weight_keys_dict[i] = _unwrap_model(nets[m_name]).weight_keys

    model_counts = {
        m_name: sum(1 for model_name in client_model_map.values() if model_name == m_name)
        for m_name in args.model_names
    }
    logging.info("Dataset: %s | model groups: %s", args.data_name, model_counts)

    proxy_extractors = {}
    
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    res_file = output_dir / "fedcsot_results.txt"
    with open(res_file, "w", encoding="utf-8") as f:
        f.write("Round\tacc\n")

    fe_fusion = DivergenceFusion(
        device=device,
        alpha_min=args.fusion_alpha_min,
        alpha_max=args.fusion_alpha_max,
    )
    logging.info(
        "FE fusion: divergence | alpha range: [%s, %s]",
        args.fusion_alpha_min,
        args.fusion_alpha_max,
    )
    for fl_round in range(args.num_rounds):
        current_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (
            1 + math.cos(math.pi * fl_round / args.num_rounds))
        logging.info("Round %d/%d | lr=%.6f", fl_round + 1, args.num_rounds, current_lr)

        PMs, mean_acc = train(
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


        aggregated_results, groups = split_and_aggregate_hetero_models(
            PMs,
            nodes_obj,
            weight_keys_dict=weight_keys_dict,
            client_model_map=client_model_map,
        )

        for m_type, result in aggregated_results.items():
            if m_type not in proxy_extractors:
                logging.info(f"Initializing ProxyExtractor for {m_type}")
                proxy_model = _maybe_parallelize(
                    ProxyExtractor(in_channels=3, ct=args.proxy_ct),
                    device,
                    gpu_ids,
                )
                proxy_extractors[m_type] = {
                    "model": proxy_model
                }
            else:
                logging.debug(f"Reusing ProxyExtractor for {m_type}")

        logging.info("Calculating response vectors for functional alignment...")

        for m_type, p_info in proxy_extractors.items():
            proxy_net = p_info["model"]
            agg_fe_weights = aggregated_results[m_type]["aggregated_FE"]
            split_threshold = groups[m_type]["threshold"]
            temp_net, fe_submodules = _build_group_fe_model(m_type, out_dim, device)
            if temp_net is None:
                continue

            _load_partial_state_dict(temp_net, agg_fe_weights)
            temp_net.eval()
            proxy_net.eval()

            all_fe_responses = []
            all_proxy_responses = []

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

                    f_s = torch.mean(feat, dim=(2, 3))
                    all_fe_responses.append(f_s)

                    f_t_map = proxy_net(img)
                    f_t = torch.mean(f_t_map, dim=(2, 3))
                    all_proxy_responses.append(f_t)

            p_info["fe_response_matrix"] = torch.cat(all_fe_responses, dim=0)
            p_info["proxy_response_matrix"] = torch.cat(all_proxy_responses, dim=0)

        logging.info("Computing feature embeddings for OT cost matrix...")

        for m_type, p_info in proxy_extractors.items():
            fe_resp = p_info["fe_response_matrix"]
            proxy_resp = p_info["proxy_response_matrix"]

            N = fe_resp.shape[0]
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
                    embed_dim=1024,
                ).to(device)

            embed_s, embed_t = projector(
                fe_resp.to(device),
                proxy_resp.to(device)
            )

            p_info["projector_module"] = projector
            p_info["projector_num_samples"] = N
            p_info["embed_s"] = embed_s
            p_info["embed_t"] = embed_t

        logging.info("Computing Optimal Transport matrices for knowledge transfer...")

        for m_type, p_info in proxy_extractors.items():
            embed_s = p_info["embed_s"]
            embed_t = p_info["embed_t"]

            C_s = embed_s.shape[0]
            C_t = embed_t.shape[0]

            cost_matrix = cosine_cost_matrix(embed_s, embed_t)

            mu = torch.ones(C_s, device=device) / C_s
            nu = torch.ones(C_t, device=device) / C_t

            P = sinkhorn_entropy_ot(
                C=cost_matrix,
                mu=mu,
                nu=nu,
                lam=args.ot_lambda,
                max_iter=100,
                tol=1e-6
            )

            p_info["transport_matrix"] = P
            p_info["cost_matrix"] = cost_matrix

        logging.info("Building OT-guided feature alignment training...")

        align_lr = 1e-3
        align_epochs = 10

        for m_type, p_info in proxy_extractors.items():
            proxy_net = p_info["model"]
            P = p_info["transport_matrix"].detach().to(device)

            C_s = P.shape[0]
            C_t = P.shape[1]
            projector = p_info["projector_module"]
            optimizer = torch.optim.Adam(
                list(proxy_net.parameters()) + list(projector.parameters()),
                lr=align_lr,
            )

            scaler = GradScaler()

            proxy_net.train()
            projector.train()

            for epoch in range(align_epochs):
                all_proxy_responses_current = []

                for batch in server_public_loader:
                    img, _ = tuple(t.to(device, non_blocking=non_blocking_transfer) for t in batch)

                    with autocast():
                        f_t_map = proxy_net(img)
                        f_t = torch.mean(f_t_map, dim=(2, 3))

                    all_proxy_responses_current.append(f_t.float())

                proxy_resp_current = torch.cat(all_proxy_responses_current, dim=0)
                fe_resp_fixed = p_info["fe_response_matrix"].to(device)

                with autocast():
                    embed_s_current, embed_t_current = projector(
                        fe_resp_fixed,
                        proxy_resp_current,
                    )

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
                    )
                    loss = loss_align_vec

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(proxy_net.parameters()) + list(projector.parameters()),
                    max_norm=10.0,
                )
                scaler.step(optimizer)
                scaler.update()

                p_info["transport_matrix"] = P_epoch
                p_info["embed_s"] = embed_s_current.detach()
                p_info["embed_t"] = embed_t_current.detach()

            logging.info("%s | OT alignment loss=%.4f", m_type, loss_align_vec.item())

            del optimizer
            torch.cuda.empty_cache()

        logging.info("Aggregating proxy feature extractors at server side...")

        proxy_state_dicts = {}
        group_data_sizes = {}

        for m_type, p_info in proxy_extractors.items():
            proxy_net = p_info["model"]
            node_ids = groups[m_type]["nodes"]

            group_data_size = sum(len(nodes_obj.train_loaders[nid].dataset) for nid in node_ids)

            proxy_state_dicts[m_type] = _unwrap_model(proxy_net).state_dict()
            group_data_sizes[m_type] = group_data_size

            logging.debug("Proxy aggregation group %s | clients=%s | data_size=%s", m_type, node_ids, group_data_size)

        total_data_size = sum(group_data_sizes.values())

        aggregated_proxy_state = {}

        first_m_type = list(proxy_state_dicts.keys())[0]
        param_keys = proxy_state_dicts[first_m_type].keys()

        for key in param_keys:
            aggregated_proxy_state[key] = torch.zeros_like(
                proxy_state_dicts[first_m_type][key], dtype=torch.float32
            )

            for m_type, state_dict in proxy_state_dicts.items():
                weight = group_data_sizes[m_type] / total_data_size if total_data_size > 0 else 1.0 / len(proxy_state_dicts)
                aggregated_proxy_state[key] += weight * state_dict[key].float()

            aggregated_proxy_state[key] = aggregated_proxy_state[key].to(
                proxy_state_dicts[first_m_type][key].dtype
            )

        global_proxy = ProxyExtractor(in_channels=3, ct=args.proxy_ct).to(device)
        global_proxy.load_state_dict(aggregated_proxy_state)
        global_proxy.eval()

        logging.info("Distributing aggregated proxy to model groups...")

        distributed_proxies = {}

        for m_type, p_info in proxy_extractors.items():
            _unwrap_model(p_info["model"]).load_state_dict(aggregated_proxy_state)

            local_proxy = ProxyExtractor(in_channels=3, ct=args.proxy_ct).to(device)
            local_proxy.load_state_dict(aggregated_proxy_state)
            local_proxy.eval()

            distributed_proxies[m_type] = local_proxy

            logging.debug("Group %s received aggregated proxy model", m_type)

        logging.info("Starting reverse knowledge transfer: global proxy -> local FE")

        reverse_align_lr = 5e-4
        reverse_align_epochs = 10

        updated_fe_weights = {}

        for m_type, p_info in proxy_extractors.items():
            global_proxy_net = distributed_proxies[m_type]
            global_proxy_net.eval()
            for param in global_proxy_net.parameters():
                param.requires_grad = False

            agg_fe_weights = aggregated_results[m_type]["aggregated_FE"]
            split_threshold = groups[m_type]["threshold"]

            local_fe_net, fe_submodules = _build_group_fe_model(m_type, out_dim, device)
            if local_fe_net is None:
                continue

            _load_partial_state_dict(local_fe_net, agg_fe_weights)

            C_s = p_info["fe_response_matrix"].shape[1]
            C_t = args.proxy_ct

            trainable_params = _collect_trainable_fe_params(
                local_fe_net,
                m_type,
                fe_submodules,
                split_threshold,
            )

            local_fe_net.train()
            embedding_projector = p_info.get("projector_module")
            if embedding_projector is None:
                logging.info("  projector_module is unavailable; skipping reverse alignment for this group")
                continue

            optimizer = torch.optim.Adam(
                trainable_params + list(embedding_projector.parameters()),
                lr=reverse_align_lr,
            )

            scaler = GradScaler()

            def forward_fe_checkpoint(x):
                feat = _forward_group_fe(
                    local_fe_net,
                    m_type,
                    fe_submodules,
                    split_threshold,
                    x,
                )
                return torch.mean(feat, dim=(2, 3))

            embedding_projector.train()
            for param in embedding_projector.parameters():
                param.requires_grad = True

            with torch.no_grad():
                all_proxy_responses_fixed = []
                for batch in server_public_loader:
                    img, _ = batch
                    img = img.to(device, non_blocking=non_blocking_transfer)
                    f_t_map = global_proxy_net(img)
                    f_t = torch.mean(f_t_map, dim=(2, 3))
                    all_proxy_responses_fixed.append(f_t)
                proxy_response_fixed = torch.cat(all_proxy_responses_fixed, dim=0)

            for epoch in range(reverse_align_epochs):
                all_fe_responses_epoch = []

                for batch in server_public_loader:
                    img, _ = batch
                    img = img.to(device, non_blocking=non_blocking_transfer)

                    with autocast():
                        f_s_epoch = checkpoint(
                            forward_fe_checkpoint,
                            img
                        )

                    all_fe_responses_epoch.append(f_s_epoch.float())

                fe_response_epoch = torch.cat(all_fe_responses_epoch, dim=0)

                with autocast():
                    embed_fe_epoch, embed_proxy_epoch = embedding_projector(
                        fe_response_epoch,
                        proxy_response_fixed,
                    )

                with torch.no_grad():
                    C_reverse_epoch = cosine_cost_matrix(embed_proxy_epoch, embed_fe_epoch)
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
                    loss_reverse_vec = compute_ot_align_loss(
                        embed_s=embed_proxy_epoch,
                        embed_t=embed_fe_epoch,
                        P=P_reverse_epoch,
                    )
                    loss = loss_reverse_vec

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    trainable_params + list(embedding_projector.parameters()),
                    max_norm=5.0,
                )
                scaler.step(optimizer)
                scaler.update()

            logging.info("%s | reverse alignment loss=%.4f", m_type, loss_reverse_vec.item())

            updated_fe_weights[m_type] = {k: v.clone() for k, v in local_fe_net.state_dict().items() if k in agg_fe_weights}

            del local_fe_net
            del fe_submodules

            torch.cuda.empty_cache()

        logging.info("Distributing updated FE to all clients within each group...")

        for m_type, group_info in groups.items():
            node_ids = group_info["nodes"]
            updated_fe = updated_fe_weights.get(m_type, None)

            if updated_fe is None:
                continue

            fusion_stats_list = []

            for node_id in node_ids:
                PMs[node_id], fusion_stats = fe_fusion.fuse_client_fe(
                    current_pm=PMs[node_id],
                    updated_fe=updated_fe,
                    alpha_base=args.fusion_alpha,
                )

                fusion_stats_list.append(fusion_stats['avg_alpha'])

            if fusion_stats_list:
                logging.info(
                    f"{m_type} | fusion alpha min={min(fusion_stats_list):.4f}, "
                    f"mean={np.mean(fusion_stats_list):.4f}, max={max(fusion_stats_list):.4f}"
                )
