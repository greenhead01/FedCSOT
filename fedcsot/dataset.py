import os
import logging

import numpy as np
import torch
import torch.utils.data
import torchvision.transforms as transforms
from PIL import Image
from torchvision.datasets import CIFAR10, CIFAR100


class TinyImageNet(torch.utils.data.Dataset):
    """Load Tiny-ImageNet-200 from the official extracted directory."""

    def __init__(self, root, train=True, transform=None, download=False):
        del download
        self.root = root
        self.transform = transform
        self.train = train
        self.samples = []
        self.targets = []

        data_dir = os.path.join(root, "tiny-imagenet-200")
        wnids_file = os.path.join(data_dir, "wnids.txt")
        if not os.path.exists(wnids_file):
            raise FileNotFoundError(
                f"Cannot find {wnids_file}. Download and extract Tiny-ImageNet-200 under {root}."
            )

        with open(wnids_file, "r", encoding="utf-8") as f:
            class_ids = [line.strip() for line in f if line.strip()]
        class_to_idx = {class_id: idx for idx, class_id in enumerate(class_ids)}

        if train:
            train_dir = os.path.join(data_dir, "train")
            for class_id in class_ids:
                image_dir = os.path.join(train_dir, class_id, "images")
                if not os.path.isdir(image_dir):
                    continue
                label = class_to_idx[class_id]
                for image_name in sorted(os.listdir(image_dir)):
                    if image_name.lower().endswith((".jpeg", ".jpg", ".png")):
                        self.samples.append((os.path.join(image_dir, image_name), label))
                        self.targets.append(label)
        else:
            val_dir = os.path.join(data_dir, "val")
            annotation_file = os.path.join(val_dir, "val_annotations.txt")
            image_dir = os.path.join(val_dir, "images")
            if not os.path.exists(annotation_file):
                raise FileNotFoundError(f"Cannot find {annotation_file}.")

            with open(annotation_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 2 or parts[1] not in class_to_idx:
                        continue
                    image_path = os.path.join(image_dir, parts[0])
                    label = class_to_idx[parts[1]]
                    self.samples.append((image_path, label))
                    self.targets.append(label)

        if not self.samples:
            raise RuntimeError(f"No Tiny-ImageNet samples found in {data_dir}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, target = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, target


class CombinedDataset(torch.utils.data.Dataset):
    """Concatenate two datasets while exposing a unified targets array."""

    def __init__(self, dataset1, dataset2):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.len1 = len(dataset1)
        self.len2 = len(dataset2)

    def __len__(self):
        return self.len1 + self.len2

    def __getitem__(self, idx):
        if idx < self.len1:
            return self.dataset1[idx]
        return self.dataset2[idx - self.len1]

    @property
    def targets(self):
        return np.concatenate([
            _targets_from_dataset(self.dataset1),
            _targets_from_dataset(self.dataset2),
        ])


def _dataset_config(data_name):
    if data_name == "cifar10":
        return {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "dataset": CIFAR10,
            "crop_size": 32,
            "download": True,
        }
    if data_name == "cifar100":
        return {
            "mean": [0.5071, 0.4865, 0.4409],
            "std": [0.2673, 0.2564, 0.2762],
            "dataset": CIFAR100,
            "crop_size": 32,
            "download": True,
        }
    if data_name == "tinyimagenet":
        return {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "dataset": TinyImageNet,
            "crop_size": 64,
            "download": False,
        }
    raise ValueError("choose data_name from ['cifar10', 'cifar100', 'tinyimagenet']")


def _build_transforms(mean, std, crop_size):
    transform_train = transforms.Compose([
        transforms.RandomCrop(crop_size, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(scale=(0.04, 0.2), ratio=(0.5, 2)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return transform_train, transform_test


def _targets_from_dataset(dataset):
    if isinstance(dataset, torch.utils.data.Subset):
        targets = _targets_from_dataset(dataset.dataset)
        return np.asarray(targets)[dataset.indices]
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    return np.asarray([dataset[i][1] for i in range(len(dataset))])


def get_num_classes_samples(dataset):
    """Return class count, per-class sample counts, and labels."""
    labels = _targets_from_dataset(dataset)
    classes, num_samples = np.unique(labels, return_counts=True)
    return len(classes), num_samples, labels


def gen_dirichlet_distribution(dataset, num_users, alpha=0.1):
    """Partition dataset indices across clients with a Dirichlet distribution."""
    if num_users <= 0:
        raise ValueError("num_users must be positive")
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    num_classes, _, labels = get_num_classes_samples(dataset)
    class_ids = np.unique(labels)
    user_data_idx = [[] for _ in range(num_users)]
    class_distribution = {usr_i: {int(c): 0 for c in class_ids} for usr_i in range(num_users)}

    for class_id in class_ids:
        class_data = np.where(labels == class_id)[0]
        np.random.shuffle(class_data)

        proportions = np.random.dirichlet(np.ones(num_users) * alpha)
        split_points = (np.cumsum(proportions)[:-1] * len(class_data)).astype(int)
        client_splits = np.split(class_data, split_points)

        for usr_i, split in enumerate(client_splits):
            user_data_idx[usr_i].extend(split.tolist())
            class_distribution[usr_i][int(class_id)] = len(split)

    sample_counts = np.asarray([len(indices) for indices in user_data_idx])
    logging.info(
        "Dirichlet split | alpha=%s | clients=%d | classes=%d | min/mean/max samples=%d/%.1f/%d",
        alpha,
        num_users,
        num_classes,
        sample_counts.min(),
        sample_counts.mean(),
        sample_counts.max(),
    )

    return user_data_idx, class_distribution


def split_data_by_class_8_1_1(
    full_data_idx,
    dataset_labels,
    dataset_size=None,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
):
    """Split one client's indices class-by-class into train, validation, and test sets."""
    del dataset_size
    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=float)
    if np.any(ratios < 0) or ratios.sum() <= 0:
        raise ValueError("split ratios must be non-negative and sum to a positive value")
    ratios = ratios / ratios.sum()

    train_idx, val_idx, test_idx = [], [], []
    full_data_idx = np.asarray(full_data_idx, dtype=int)
    if full_data_idx.size == 0:
        return train_idx, val_idx, test_idx

    labels = np.asarray(dataset_labels)
    client_labels = labels[full_data_idx]

    for class_id in np.unique(client_labels):
        class_indices = full_data_idx[client_labels == class_id].copy()
        np.random.shuffle(class_indices)

        total = len(class_indices)
        train_size = int(np.floor(total * ratios[0]))
        val_size = int(np.floor(total * ratios[1]))

        if total > 0 and train_size == 0:
            train_size = 1
        if train_size + val_size > total:
            val_size = max(0, total - train_size)

        val_end = train_size + val_size
        train_idx.extend(class_indices[:train_size].tolist())
        val_idx.extend(class_indices[train_size:val_end].tolist())
        test_idx.extend(class_indices[val_end:].tolist())

    return train_idx, val_idx, test_idx


def _make_loader(dataset, batch_size, shuffle, drop_last, pin_memory, num_workers,
                 persistent_workers, prefetch_factor):
    params = {
        "batch_size": batch_size,
        "shuffle": shuffle and len(dataset) > 0,
        "pin_memory": pin_memory,
        "num_workers": num_workers,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        params["persistent_workers"] = persistent_workers
        params["prefetch_factor"] = prefetch_factor
    return torch.utils.data.DataLoader(dataset, **params)


def _class_distribution(labels, indices, class_ids):
    labels = np.asarray(labels)
    if len(indices) == 0:
        return {int(class_id): 0 for class_id in class_ids}
    selected_labels = labels[np.asarray(indices, dtype=int)]
    return {
        int(class_id): int(np.sum(selected_labels == class_id))
        for class_id in class_ids
    }


def gen_dirichlet_loaders_with_split(
    data_name,
    data_path,
    num_users,
    bz,
    alpha=0.1,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    pin_memory=True,
    num_workers=0,
    persistent_workers=False,
    prefetch_factor=2,
    public_indices=None,
):
    """Create per-client loaders after Dirichlet partitioning."""
    config = _dataset_config(data_name)
    transform_train, transform_test = _build_transforms(
        config["mean"],
        config["std"],
        config["crop_size"],
    )

    data_obj = config["dataset"]
    full_train_dataset = data_obj(
        data_path,
        train=True,
        download=config["download"],
        transform=transform_train,
    )
    full_test_dataset = data_obj(
        data_path,
        train=False,
        download=config["download"],
        transform=transform_test,
    )

    all_train_indices = set(range(len(full_train_dataset)))
    public_set = set(public_indices) if public_indices is not None else set()
    remaining_train_indices = sorted(all_train_indices - public_set)
    filtered_train_dataset = torch.utils.data.Subset(full_train_dataset, remaining_train_indices)
    combined_dataset = CombinedDataset(filtered_train_dataset, full_test_dataset)

    user_data_idx, _ = gen_dirichlet_distribution(combined_dataset, num_users, alpha=alpha)
    combined_targets = combined_dataset.targets
    class_ids = np.unique(combined_targets)

    train_loaders, val_loaders, test_loaders = [], [], []
    train_sample_count, val_sample_count, test_sample_count = [], [], []
    train_class_distribution, val_class_distribution, test_class_distribution = [], [], []

    for usr_i in range(num_users):
        train_idx, val_idx, test_idx = split_data_by_class_8_1_1(
            user_data_idx[usr_i],
            combined_targets,
            len(combined_dataset),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        train_subset = torch.utils.data.Subset(combined_dataset, train_idx)
        val_subset = torch.utils.data.Subset(combined_dataset, val_idx)
        test_subset = torch.utils.data.Subset(combined_dataset, test_idx)

        train_loaders.append(
            _make_loader(
                train_subset,
                bz,
                shuffle=True,
                drop_last=True,
                pin_memory=pin_memory,
                num_workers=num_workers,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            )
        )
        val_loaders.append(
            _make_loader(
                val_subset,
                bz,
                shuffle=False,
                drop_last=False,
                pin_memory=pin_memory,
                num_workers=num_workers,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            )
        )
        test_loaders.append(
            _make_loader(
                test_subset,
                bz,
                shuffle=False,
                drop_last=False,
                pin_memory=pin_memory,
                num_workers=num_workers,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            )
        )

        train_sample_count.append(len(train_idx))
        val_sample_count.append(len(val_idx))
        test_sample_count.append(len(test_idx))
        train_class_distribution.append(_class_distribution(combined_targets, train_idx, class_ids))
        val_class_distribution.append(_class_distribution(combined_targets, val_idx, class_ids))
        test_class_distribution.append(_class_distribution(combined_targets, test_idx, class_ids))

    train_counts = np.asarray(train_sample_count)
    test_counts = np.asarray(test_sample_count)
    logging.info(
        "Client loaders | train min/mean/max=%d/%.1f/%d | test min/mean/max=%d/%.1f/%d",
        train_counts.min(),
        train_counts.mean(),
        train_counts.max(),
        test_counts.min(),
        test_counts.mean(),
        test_counts.max(),
    )

    return (
        train_loaders,
        val_loaders,
        test_loaders,
        train_sample_count,
        val_sample_count,
        test_sample_count,
        train_class_distribution,
        val_class_distribution,
        test_class_distribution,
    )
