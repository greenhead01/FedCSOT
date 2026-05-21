import random
import os
from collections import defaultdict

import numpy as np
import torch.utils.data
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, CIFAR100, MNIST
from PIL import Image


class TinyImageNet(torch.utils.data.Dataset):
    """Load Tiny-ImageNet-200 from the official extracted directory."""

    def __init__(self, root, train=True, transform=None, download=False):
        self.root = root
        self.transform = transform
        self.train = train
        self.samples = []
        self.targets = []

        data_dir = os.path.join(root, 'tiny-imagenet-200')
        wnids_file = os.path.join(data_dir, 'wnids.txt')
        if not os.path.exists(wnids_file):
            raise FileNotFoundError(
                f"Cannot find {wnids_file}. Please download and extract Tiny-ImageNet-200 under {root}."
            )

        with open(wnids_file, 'r', encoding='utf-8') as f:
            class_ids = [line.strip() for line in f if line.strip()]
        class_to_idx = {class_id: idx for idx, class_id in enumerate(class_ids)}

        if train:
            train_dir = os.path.join(data_dir, 'train')
            for class_id in class_ids:
                image_dir = os.path.join(train_dir, class_id, 'images')
                if not os.path.isdir(image_dir):
                    continue
                label = class_to_idx[class_id]
                for image_name in sorted(os.listdir(image_dir)):
                    if image_name.lower().endswith(('.jpeg', '.jpg', '.png')):
                        self.samples.append((os.path.join(image_dir, image_name), label))
                        self.targets.append(label)
        else:
            val_dir = os.path.join(data_dir, 'val')
            annotation_file = os.path.join(val_dir, 'val_annotations.txt')
            image_dir = os.path.join(val_dir, 'images')
            if not os.path.exists(annotation_file):
                raise FileNotFoundError(f"Cannot find {annotation_file}.")

            with open(annotation_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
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
        img = Image.open(image_path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, target



#瀵规暟鎹泦杩涜褰掍竴鍖栧拰鏁版嵁澧炲己鎿嶄綔
#鐒跺悗鍦ㄨ繘琛岄殢鏈哄垝鍒嗚缁冮泦鍜岄獙璇侀泦锛屼互鍙婃祴璇曢泦
def get_datasets(data_name, dataroot, normalize=True, val_size=10000):
    """
    get_datasets returns train/val/test data splits of CIFAR10/100 datasets
    :param data_name: name of dataset, choose from [cifar10, cifar100]
    :param dataroot: root to data dir
    :param normalize: True/False to normalize the data
    :param val_size: validation split size (in #samples)
    :return: train_set, val_set, test_set (tuple of pytorch dataset/subset)
    """

    if data_name =='cifar10':
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = CIFAR10
    elif data_name == 'cifar100':
        norm_mean = [0.5071, 0.4865, 0.4409]
        norm_std = [0.2673, 0.2564, 0.2762]
        data_obj = CIFAR100
    elif data_name == 'mnist':
        norm_mean = [0.5071]
        norm_std = [0.2673]
        data_obj = MNIST
    else:
        raise ValueError("choose data_name from ['mnist', 'cifar10', 'cifar100']")


    transform_train = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
            transforms.RandomHorizontalFlip(),
            transforms.RandomErasing(scale=(0.04, 0.2), ratio=(0.5, 2)),
            transforms.RandomCrop(32, padding=4)
        ])

    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ])

    dataset = data_obj(
        dataroot,
        train=True,
        download=True,
        transform=transform_train
    )

    test_set = data_obj(
        dataroot,
        train=False,
        download=True,
        transform=transform_test
    )

    train_size = len(dataset) - val_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    return train_set, val_set, test_set


def get_num_classes_samples(dataset):
    """
    extracts info about certain dataset
    :param dataset: pytorch dataset object
    :return: dataset info number of classes, number of samples, list of labels
    """
    # ---------------#
    # Extract labels #
    # ---------------#
    #isinstance()鍑芥暟鐢ㄤ簬鍒ゆ柇涓€涓璞℃槸鍚︽槸涓€涓凡鐭ョ殑绫诲瀷锛岃繑鍥炲€间负True鎴朏alse
    if isinstance(dataset, torch.utils.data.Subset):
        if isinstance(dataset.dataset.targets, list):
            data_labels_list = np.array(dataset.dataset.targets)[dataset.indices]
        else:
            data_labels_list = dataset.dataset.targets[dataset.indices]
    else:
        if isinstance(dataset.targets, list):
            data_labels_list = np.array(dataset.targets)
        else:
            data_labels_list = dataset.targets
    classes, num_samples = np.unique(data_labels_list, return_counts=True)
    num_classes = len(classes)
    return num_classes, num_samples, data_labels_list


def gen_classes_per_node(dataset, num_users, classes_per_user=2, high_prob=0.6, low_prob=0.4): #high_prob=0.6, low_prob=0.4
    """
    creates the data distribution of each client
    :param dataset: pytorch dataset object
    :param num_users: number of clients
    :param classes_per_user: number of classes assigned to each client
    :param high_prob: highest prob sampled     瀹㈡埛绔垎閰嶅埌鏌愪釜绫诲埆鏃讹紝璇ョ被鍒牱鏈殑鏈€澶у垎閰嶆瘮渚?    :param low_prob: lowest prob sampled     瀹㈡埛绔垎閰嶅埌鏌愪釜绫诲埆鏃讹紝璇ョ被鍒牱鏈殑鏈€灏忓垎閰嶆瘮渚?    :return: dictionary mapping between classes and proportions, each entry refers to other client
    """
    #get_num_classes_samples()鍑芥暟鐢ㄤ簬鎻愬彇鏁版嵁闆嗙殑绫诲埆淇℃伅
    #num_classes鏄暟鎹泦鐨勭被鍒暟閲?    #num_samples鏄瘡涓被鍒殑鏍锋湰鏁伴噺锛岃繖閲屾槸涓€涓暟缁勶紝姣忎釜鍏冪礌鏄搴旂被鍒殑鏍锋湰鏁伴噺锛岄偅涓轰粈涔堜笉鏄竴鏍风殑鏁伴噺
    #鍥犱负姣忎釜绫诲埆琚垎閰嶇粰澶氫釜瀹㈡埛绔紝姒傜巼p鏄殢鏈哄垎閰嶇殑
    num_classes, num_samples, _ = get_num_classes_samples(dataset)

    # -------------------------------------------#
    # Divide classes + num samples for each user #
    # -------------------------------------------#
    # assert (classes_per_user * num_users) % num_classes == 0, "equal classes appearance is needed"
    count_per_class = (classes_per_user * num_users) // num_classes
    class_dict = {}
    for i in range(num_classes):
        # sampling alpha_i_c
        #uniform()鍑芥暟鐢ㄤ簬鐢熸垚涓€涓寚瀹氳寖鍥村唴鐨勯殢鏈烘诞鐐规暟
        #low_prob鏄鎴风鍒嗛厤鍒版煇涓被鍒椂锛岃绫诲埆鏍锋湰鐨勬渶灏忓垎閰嶆瘮渚?        #high_prob鏄鎴风鍒嗛厤鍒版煇涓被鍒椂锛岃绫诲埆鏍锋湰鐨勬渶澶у垎閰嶆瘮渚?        #count_per_class鏄瘡涓鎴风鍒嗛厤鍒扮殑璇ョ被鍒牱鏈殑鏁伴噺
        probs = np.random.uniform(low_prob, high_prob, size=count_per_class)
        # normalizing
        
        probs_norm = (probs / probs.sum()).tolist()
        # probs_norm = [1 / count_per_class] * count_per_class  # balanced
        class_dict[i] = {'count': count_per_class, 'prob': probs_norm}

    # -------------------------------------#
    # Assign each client with data indexes #
    # -------------------------------------#
    class_partitions = defaultdict(list)
    for i in range(num_users):
        c = []
        for _ in range(classes_per_user):
            class_counts = [class_dict[i]['count'] for i in range(num_classes)]
            max_class_counts = np.where(np.array(class_counts) == max(class_counts))[0]
            c.append(np.random.choice(max_class_counts))
            class_dict[c[-1]]['count'] -= 1
        class_partitions['class'].append(c)
        class_partitions['prob'].append([class_dict[i]['prob'].pop() for i in c])
    return class_partitions


def gen_data_split(dataset, num_users, class_partitions):
    """
    divide data indexes for each client based on class_partition
    :param dataset: pytorch dataset object (train/val/test)
    :param num_users: number of clients
    :param class_partitions: proportion of classes per client
    :return: dictionary mapping client to its indexes
    """
    num_classes, num_samples, data_labels_list = get_num_classes_samples(dataset)

    # -------------------------- #
    # Create class index mapping #
    # -------------------------- #
    data_class_idx = {i: np.where(data_labels_list == i)[0] for i in range(num_classes)}

    # --------- #
    # Shuffling #
    # --------- #
    for data_idx in data_class_idx.values():
        random.shuffle(data_idx)

    # ------------------------------ #
    # Assigning samples to each user #
    # ------------------------------ #
    user_data_idx = [[] for i in range(num_users)]
    for usr_i in range(num_users):
        #杩欓噷浼氱Щ闄ゅ凡缁忓垎閰嶇粰瀹㈡埛绔殑鏍锋湰绱㈠紩
        for c, p in zip(class_partitions['class'][usr_i], class_partitions['prob'][usr_i]):
            end_idx = int(num_samples[c] * p)
            user_data_idx[usr_i].extend(data_class_idx[c][:end_idx])
            data_class_idx[c] = data_class_idx[c][end_idx:]

    return user_data_idx


def gen_dirichlet_distribution(dataset, num_users, alpha=0.1):
    """
    浣跨敤鐙勫埄鍏嬮浄鍒嗗竷杩涜鏁版嵁鍒掑垎锛屾ā鎷熶笉鍚屽鎴风鐨勬暟鎹紓璐ㄦ€?    :param dataset: pytorch dataset object
    :param num_users: number of clients
    :param alpha: 鐙勫埄鍏嬮浄鍒嗗竷鐨勬祿搴﹀弬鏁帮紝鎺у埗鏁版嵁寮傝川鎬?                  alpha瓒婂皬锛屾暟鎹紓璐ㄦ€ц秺寮猴紙涓嶅悓瀹㈡埛绔殑鏁版嵁鍒嗗竷宸紓瓒婂ぇ锛?                  alpha瓒婂ぇ锛屾暟鎹紓璐ㄦ€ц秺寮憋紙涓嶅悓瀹㈡埛绔殑鏁版嵁鍒嗗竷瓒婄浉浼硷級
    :return: user_data_idx: 姣忎釜瀹㈡埛绔垎閰嶇殑鏍锋湰绱㈠紩鍒楄〃
             class_distribution: 瀛楀吀锛岃褰曟瘡涓鎴风姣忎釜绫诲埆鐨勬牱鏈暟閲?    """
    num_classes, num_samples, data_labels_list = get_num_classes_samples(dataset)

    # 鍒涘缓绫诲埆鍒版牱鏈储寮曠殑鏄犲皠
    data_class_idx = {i: np.where(data_labels_list == i)[0] for i in range(num_classes)}
    
    for data_idx in data_class_idx.values():
        random.shuffle(data_idx)

    # 瀵规瘡涓被鍒紝浣跨敤鐙勫埄鍏嬮浄鍒嗗竷鐢熸垚鍒嗛厤姣斾緥
    class_proportion = np.random.dirichlet(np.ones(num_users) * alpha, size=num_classes)
    
    user_data_idx = [[] for _ in range(num_users)]
    class_distribution = {usr_i: {} for usr_i in range(num_users)}
    
    for class_id in range(num_classes):
        class_data = data_class_idx[class_id]
        class_size = len(class_data)
        
        # 鏍规嵁鐙勫埄鍏嬮浄鍒嗗竷鐨勬瘮渚嬪垎閰嶈绫诲埆鐨勬牱鏈?        proportions = class_proportion[class_id]
        proportions = (proportions * class_size).astype(int)
        
        # 澶勭悊鑸嶅叆璇樊锛岀‘淇濇墍鏈夋牱鏈兘琚垎閰?        diff = class_size - proportions.sum()
        if diff > 0:
            proportions[-1] += diff
        elif diff < 0:
            proportions[-1] += diff
        
        # 鍒嗛厤鏍锋湰缁欏悇涓鎴风
        start_idx = 0
        for usr_i in range(num_users):
            end_idx = start_idx + proportions[usr_i]
            user_data_idx[usr_i].extend(class_data[start_idx:end_idx].tolist())
            class_distribution[usr_i][class_id] = proportions[usr_i]
            start_idx = end_idx
    
    # 鎵撳嵃鏁版嵁鍒嗗竷缁熻淇℃伅
    print("\n=== 鐙勫埄鍏嬮浄鍒嗗竷鏁版嵁鍒掑垎缁熻 (alpha={}) ===".format(alpha))
    for usr_i in range(num_users):
        total_samples = len(user_data_idx[usr_i])
        print("\n瀹㈡埛绔?{}: 鎬绘牱鏈暟 = {}".format(usr_i, total_samples))
        class_info = []
        for class_id in range(num_classes):
            count = class_distribution[usr_i][class_id]
            percentage = (count / total_samples * 100) if total_samples > 0 else 0
            class_info.append("绫诲埆{}:{:.0f}({:.1f}%)".format(class_id, count, percentage))
        print("  " + " ".join(class_info))

    return user_data_idx, class_distribution


def split_data_by_class_8_1_1(full_data_idx, dataset_labels, dataset_size, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    瀵规瘡涓被鍒垎鍒寜8:1:1鐨勬瘮渚嬪垝鍒嗕负璁粌闆嗐€侀獙璇侀泦鍜屾祴璇曢泦
    褰撹绠楀嚭鏉ョ殑鏁伴噺涓嶆槸鏁存暟鏃讹細璁粌闆嗗拰楠岃瘉闆嗗悜涓婅繘浣嶏紙ceil锛夛紝娴嬭瘯闆嗙敤鎬绘暟鍑忓幓涓よ€?    :param full_data_idx: 瀹㈡埛绔殑鍏ㄩ儴鏁版嵁绱㈠紩鍒楄〃
    :param dataset_labels: 瀹屾暣鏁版嵁闆嗙殑鏍囩
    :param dataset_size: 鏁版嵁闆嗘€诲ぇ灏?    :param train_ratio: 璁粌闆嗘瘮渚嬶紝榛樿0.8
    :param val_ratio: 楠岃瘉闆嗘瘮渚嬶紝榛樿0.1
    :param test_ratio: 娴嬭瘯闆嗘瘮渚嬶紝榛樿0.1
    :return: train_idx, val_idx, test_idx 涓変釜鍒楄〃
    """
    train_idx = []
    val_idx = []
    test_idx = []
    
    # 鑾峰彇瀹㈡埛绔嫢鏈夌殑鎵€鏈夌被鍒?    client_labels = dataset_labels[full_data_idx]
    unique_classes = np.unique(client_labels)
    
    # 瀵规瘡涓被鍒垎鍒繘琛?:1:1鍒嗗壊
    for class_id in unique_classes:
        # 鑾峰彇璇ョ被鍒殑鎵€鏈夋牱鏈储寮?        class_mask = client_labels == class_id
        class_indices = np.array(full_data_idx)[class_mask]
        
        # 闅忔満鎵撲贡
        np.random.shuffle(class_indices)
        
        # 鎸夋瘮渚嬪垎鍓?8:2 -> 璁粌闆?娴嬭瘯闆嗭紝楠岃瘉闆嗕负绌?        total_class_samples = len(class_indices)
        train_size = int(np.ceil(total_class_samples * 0.8))
        val_size = 0
        # 娴嬭瘯闆?= 鎬绘暟 - 璁粌闆?        test_size = total_class_samples - train_size
        
        train_idx.extend(class_indices[:train_size].tolist())
        val_idx.extend([])
        test_idx.extend(class_indices[train_size:].tolist())
    
    return train_idx, val_idx, test_idx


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
    """
    浣跨敤鐙勫埄鍏嬮浄鍒嗗竷鐢熸垚姣忎釜瀹㈡埛绔殑train/val/test鏁版嵁鍔犺浇鍣?    姣忎釜瀹㈡埛绔厛閫氳繃鐙勫埄鍏嬮浄鍒嗗竷鍒嗛厤鍏ㄩ儴鏁版嵁锛岀劧鍚庢寜8:1:1姣斾緥鍒嗗壊涓鸿缁冮泦銆侀獙璇侀泦鍜屾祴璇曢泦
    :param data_name: name of dataset, choose from [cifar10, cifar100, mnist]
    :param data_path: root path for data dir
    :param num_users: number of clients
    :param bz: batch size
    :param alpha: 鐙勫埄鍏嬮浄鍒嗗竷鐨勬祿搴﹀弬鏁帮紝鎺у埗鏁版嵁寮傝川鎬?    :param train_ratio: 璁粌闆嗘瘮渚嬶紝榛樿0.8
    :param val_ratio: 楠岃瘉闆嗘瘮渚嬶紝榛樿0.1
    :param test_ratio: 娴嬭瘯闆嗘瘮渚嬶紝榛樿0.1
    :return: train_loaders, val_loaders, test_loaders, train_sample_count, val_sample_count, test_sample_count, train_class_distribution, val_class_distribution, test_class_distribution
    """
    loader_params = {
        "batch_size": bz,
        "shuffle": False,
        "pin_memory": pin_memory,
        "num_workers": num_workers,
        "drop_last": False,
    }
    if num_workers > 0:
        loader_params["persistent_workers"] = persistent_workers
        loader_params["prefetch_factor"] = prefetch_factor
    
    # 鑾峰彇鍘熷瀹屾暣鏁版嵁闆嗭紙涓嶅垎鍓诧級
    if data_name == 'cifar10':
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = CIFAR10
        crop_size = 32
    elif data_name == 'cifar100':
        norm_mean = [0.5071, 0.4865, 0.4409]
        norm_std = [0.2673, 0.2564, 0.2762]
        data_obj = CIFAR100
        crop_size = 32
    elif data_name == 'mnist':
        norm_mean = [0.5071]
        norm_std = [0.2673]
        data_obj = MNIST
        crop_size = 28
    elif data_name == 'tinyimagenet':
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = TinyImageNet
        crop_size = 64
    else:
        raise ValueError("choose data_name from ['mnist', 'cifar10', 'cifar100', 'tinyimagenet']")

    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
        transforms.RandomHorizontalFlip(),
        transforms.RandomErasing(scale=(0.04, 0.2), ratio=(0.5, 2)),
        transforms.RandomCrop(crop_size, padding=4)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    
    # 鑾峰彇瀹屾暣鐨勮缁冩暟鎹泦鍜屾祴璇曟暟鎹泦
    full_train_dataset = data_obj(data_path, train=True, download=True, transform=transform_train)
    full_test_dataset = data_obj(data_path, train=False, download=True, transform=transform_test)
    
    class CombinedDataset(torch.utils.data.Dataset):
        """Combine two datasets."""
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
            # 娴嬭瘯闆嗛儴鍒嗭紝寮哄埗鐢?transform_test
            sample, label = self.dataset2[idx - self.len1]
            # 濡傛灉 dataset2 鐨?transform 宸茬粡鏄?transform_test锛屽垯鐩存帴杩斿洖
            return sample, label
        
        @property
        def targets(self):
            """鍚堝苟涓や釜鏁版嵁闆嗙殑targets"""
            def _get_targets(ds):
                if isinstance(ds, torch.utils.data.Subset):
                    ds_targets = ds.dataset.targets
                    if isinstance(ds_targets, list):
                        ds_targets = np.array(ds_targets)
                    return ds_targets[ds.indices]
                elif hasattr(ds, 'targets'):
                    return ds.targets
                else:
                    return np.array([ds[i][1] for i in range(len(ds))])
                    
            targets1 = _get_targets(self.dataset1)
            targets2 = _get_targets(self.dataset2)
            
            if isinstance(targets1, list):
                targets1 = np.array(targets1)
            if isinstance(targets2, list):
                targets2 = np.array(targets2)
            return np.concatenate([targets1, targets2])
    
    
    all_train_indices = set(range(len(full_train_dataset)))
    public_set = set(public_indices) if public_indices is not None else set()
    remaining_train_indices = sorted(list(all_train_indices - public_set))
    
    filtered_train_dataset = torch.utils.data.Subset(full_train_dataset, remaining_train_indices)

    combined_dataset = CombinedDataset(filtered_train_dataset, full_test_dataset)
    
    print("\n" + "="*80)
    print("鏁版嵁闆嗗垝鍒嗘ā寮忥細鍘熺敓鏁版嵁闆嗗墧闄ら噸鍙?-> 鐙勫埄鍏嬮浄鍒嗗竷 -> 姣忎釜瀹㈡埛绔瘡涓被鍒?:2鍒嗗壊")
    print("="*80)
    
    user_data_idx, class_distribution = gen_dirichlet_distribution(combined_dataset, num_users, alpha=alpha)
    combined_targets = combined_dataset.targets
    
    # 涓烘瘡涓鎴风鍒涘缓鏁版嵁鍔犺浇鍣?    train_loaders = []
    val_loaders = []
    test_loaders = []
    
    train_sample_count = []
    val_sample_count = []
    test_sample_count = []
    
    num_classes_dataset, _, _ = get_num_classes_samples(combined_dataset)
    train_class_distribution = [{class_id: 0 for class_id in range(num_classes_dataset)} for _ in range(num_users)]
    val_class_distribution = [{class_id: 0 for class_id in range(num_classes_dataset)} for _ in range(num_users)]
    test_class_distribution = [{class_id: 0 for class_id in range(num_classes_dataset)} for _ in range(num_users)]
    
    for usr_i in range(num_users):
        client_full_idx = user_data_idx[usr_i]
        
        # 瀵硅瀹㈡埛绔殑姣忎釜绫诲埆鍒嗗埆鎸?:1:1鍒嗗壊
        train_idx, val_idx, test_idx = split_data_by_class_8_1_1(
            client_full_idx,
            combined_targets,
            len(combined_dataset),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio
        )
        
        # 缁熻璁粌/楠岃瘉/娴嬭瘯闆嗕腑姣忎釜绫诲埆鐨勬牱鏈暟閲?        train_targets = combined_targets[train_idx]
        val_targets = combined_targets[val_idx]
        test_targets = combined_targets[test_idx]
        
        for class_id in range(num_classes_dataset):
            train_class_distribution[usr_i][class_id] = np.sum(train_targets == class_id)
            val_class_distribution[usr_i][class_id] = np.sum(val_targets == class_id)
            test_class_distribution[usr_i][class_id] = np.sum(test_targets == class_id)
        
        # 鍒涘缓璁粌闆嗗姞杞藉櫒
        train_subset = torch.utils.data.Subset(combined_dataset, train_idx)
        train_params = loader_params.copy()
        train_params['shuffle'] = True
        train_params['drop_last'] = True
        train_loaders.append(torch.utils.data.DataLoader(train_subset, **train_params))
        train_sample_count.append(len(train_idx))
        
        # 鍒涘缓楠岃瘉闆嗗姞杞藉櫒 (搴熼櫎)
        val_loaders.append([])
        val_sample_count.append(0)
        
        # 鍒涘缓娴嬭瘯闆嗗姞杞藉櫒
        test_subset = torch.utils.data.Subset(combined_dataset, test_idx)
        test_params = loader_params.copy()
        test_params['shuffle'] = False
        test_params['drop_last'] = False
        test_loaders.append(torch.utils.data.DataLoader(test_subset, **test_params))
        test_sample_count.append(len(test_idx))
    
    print("\n=== Training samples per client/class ===")
    for usr_i in range(num_users):
        print("\n瀹㈡埛绔?{}: 鎬绘牱鏈暟 = {}".format(usr_i, train_sample_count[usr_i]))
        class_info = []
        for class_id in range(num_classes_dataset):
            count = train_class_distribution[usr_i][class_id]
            percentage = (count / train_sample_count[usr_i] * 100) if train_sample_count[usr_i] > 0 else 0
            class_info.append("绫诲埆{}:{:.0f}({:.1f}%)".format(class_id, count, percentage))
        print("  " + " ".join(class_info))
    
    print("\n=== Validation samples per client/class ===")
    for usr_i in range(num_users):
        print("\n瀹㈡埛绔?{}: 鎬绘牱鏈暟 = {}".format(usr_i, val_sample_count[usr_i]))
        class_info = []
        for class_id in range(num_classes_dataset):
            count = val_class_distribution[usr_i][class_id]
            percentage = (count / val_sample_count[usr_i] * 100) if val_sample_count[usr_i] > 0 else 0
            class_info.append("绫诲埆{}:{:.0f}({:.1f}%)".format(class_id, count, percentage))
        print("  " + " ".join(class_info))
    
    print("\n=== Test samples per client/class ===")
    for usr_i in range(num_users):
        print("\n瀹㈡埛绔?{}: 鎬绘牱鏈暟 = {}".format(usr_i, test_sample_count[usr_i]))
        class_info = []
        for class_id in range(num_classes_dataset):
            count = test_class_distribution[usr_i][class_id]
            percentage = (count / test_sample_count[usr_i] * 100) if test_sample_count[usr_i] > 0 else 0
            class_info.append("绫诲埆{}:{:.0f}({:.1f}%)".format(class_id, count, percentage))
        print("  " + " ".join(class_info))
    
    return train_loaders, val_loaders, test_loaders, train_sample_count, val_sample_count, test_sample_count, train_class_distribution, val_class_distribution, test_class_distribution


def gen_random_loaders(
    data_name,
    data_path,
    num_users,
    bz,
    classes_per_user,
    LowProb,
    pin_memory=True,
    num_workers=0,
    persistent_workers=False,
    prefetch_factor=2,
):
    """
    generates train/val/test loaders of each client
    :param data_name: name of dataset, choose from [cifar10, cifar100]
    :param data_path: root path for data dir
    :param num_users: number of clients
    :param bz: batch size
    :param classes_per_user: number of classes assigned to each client
    :return: train/val/test loaders of each client, list of pytorch dataloaders
    """
    #shuffle=False鏄负浜嗗湪璁粌鏃讹紝姣忎釜batch涓殑鏍锋湰鏄殢鏈虹殑锛岃€屼笉鏄寜鐓х被鍒『搴忔帓鍒楃殑
    #pin_memory=True鏄负浜嗗皢鏁版嵁鍔犺浇鍒癎PU鍐呭瓨涓紝鍔犻€熻缁?    # num_workers=0鏄负浜嗗湪Windows绯荤粺涓繍琛屼唬鐮侊紝閬垮厤澶氱嚎绋嬮棶棰?
    loader_params = {
        "batch_size": bz,
        "shuffle": False,
        "pin_memory": pin_memory,
        "num_workers": num_workers,
        "drop_last": False,
    }
    if num_workers > 0:
        loader_params["persistent_workers"] = persistent_workers
        loader_params["prefetch_factor"] = prefetch_factor
    dataloaders = []
    #瀵规暟鎹繘琛屽綊涓€鍖栧拰鏁版嵁澧炲己鎿嶄綔
    datasets = get_datasets(data_name, data_path, normalize=True) # datasets: train_set, val_set, test_set
    #i鏄寚datasets涓殑绗琲涓暟鎹泦锛屽嵆train_set, val_set, test_set
    for i, d in enumerate(datasets):
        # ensure same partition for train/test/val
        if i == 0: # train set
            #cls_partitions鏄竴涓瓧鍏革紝鐢ㄤ簬瀛樺偍姣忎釜瀹㈡埛绔垎閰嶅埌鐨勭被鍒拰绫诲埆姣斾緥
            #gen_classes_per_node()鍑芥暟鐢ㄤ簬鐢熸垚姣忎釜瀹㈡埛绔垎閰嶅埌鐨勭被鍒拰绫诲埆姣斾緥
            cls_partitions = gen_classes_per_node(d, num_users, classes_per_user, 0.6, LowProb)
            # print(cls_partitions)

            loader_params['shuffle'] = True
            # 瀵硅缁冮泦鍚敤 drop_last锛岄伩鍏嶅嚭鐜?batch_size=1 瀵艰嚧 BatchNorm 鍦ㄨ缁冩椂鎶ラ敊
            loader_params['drop_last'] = True
        #usr_subset_idx鏄竴涓垪琛紝鐢ㄤ簬瀛樺偍姣忎釜瀹㈡埛绔垎閰嶅埌鐨勬牱鏈储寮?        #gen_data_split()鍑芥暟鐢ㄤ簬鏍规嵁绫诲埆姣斾緥鍜屾牱鏈暟閲忥紝灏嗘暟鎹泦鍒嗛厤缁欐瘡涓鎴风
        #涓轰粈涔堣绠楀嚭鏉ョ殑鏍锋湰鏁颁細鏈夋尝鍔紵
        #鍥犱负姣忎釜绫诲埆琚垎閰嶇粰澶氫釜瀹㈡埛绔紝姒傜巼p鏄殢鏈哄垎閰嶇殑
        #姣忎釜瀹㈡埛绔殑璁粌闆?楠岃瘉闆?娴嬭瘯闆嗭紝涓夎€呬娇鐢ㄧ殑cls_partitions鏄浉鍚岀殑
        
        usr_subset_idx = gen_data_split(d, num_users, cls_partitions)

        if i == 0:
            train_sample_count = [len(i) for i in usr_subset_idx]
        elif i == 1:
            eval_sample_count = [len(i) for i in usr_subset_idx]
        else:
            test_sample_count = [len(i) for i in usr_subset_idx]
        # create subsets for each client
        subsets = list(map(lambda x: torch.utils.data.Subset(d, x), usr_subset_idx))
        # create dataloaders from subsets
        params = loader_params.copy()
        if i == 0:
            params['shuffle'] = True
            params['drop_last'] = True
        else:
            params['shuffle'] = False
            params['drop_last'] = False
        dataloaders.append(list(map(lambda x: torch.utils.data.DataLoader(x, **params), subsets)))

    return dataloaders[0],dataloaders[1],dataloaders[2],train_sample_count,eval_sample_count,test_sample_count


def get_cifar_test_loader(data_name, data_path, bz, num_workers=0):
    """
    Load the original CIFAR test split.
    :param data_name: dataset name, choose from ['cifar10', 'cifar100']
    :param data_path: dataset root path
    :param bz: batch size
    :param num_workers: number of dataloader workers
    :return: test_loader, num_classes, test_sample_count
    """
    if data_name == 'cifar10':
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]
        data_obj = CIFAR10
        num_classes = 10
    elif data_name == 'cifar100':
        norm_mean = [0.5071, 0.4865, 0.4409]
        norm_std = [0.2673, 0.2564, 0.2762]
        data_obj = CIFAR100
        num_classes = 100
    else:
        raise ValueError("choose data_name from ['cifar10', 'cifar100']")
    
    # 娴嬭瘯闆嗙殑鏁版嵁鍙樻崲锛堜笉闇€瑕佹暟鎹寮猴級
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    
    # 鍔犺浇娴嬭瘯闆嗭紙10000寮犲浘鐗囷級
    test_dataset = data_obj(
        data_path,
        train=False,
        download=True,
        transform=transform_test
    )
    loader_params = {
        "batch_size": bz,
        "shuffle": True,
        "pin_memory": True,
        "num_workers": num_workers,
        "drop_last": False
    }
    
    test_loader = torch.utils.data.DataLoader(test_dataset, **loader_params)
    test_sample_count = len(test_dataset)
    
    print("\n=== CIFAR娴嬭瘯闆嗗姞杞藉畬鎴?===")
    print("鏁版嵁闆? {}".format(data_name))
    print("娴嬭瘯闆嗘牱鏈暟: {}".format(test_sample_count))
    print("绫诲埆鏁? {}".format(num_classes))
    print("Batch Size: {}".format(bz))
    
    return test_loader, num_classes, test_sample_count
