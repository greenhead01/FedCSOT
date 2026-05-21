from fedcsot.dataset import gen_random_loaders, gen_dirichlet_loaders_with_split


class BaseNodes:
    def __init__(
            self,
            data_name,
            data_path,
            n_nodes,
            batch_size=128,
            classes_per_node=2,
            LowProb=0.4,
            use_dirichlet=True,
        dirichlet_alpha=0.1,
        pin_memory=True,
        num_workers=0,
        persistent_workers=False,
        prefetch_factor=2,
        public_indices=None,
    ):

        self.data_name = data_name
        self.data_path = data_path
        self.n_nodes = n_nodes
        self.classes_per_node = classes_per_node
        self.LowProb = LowProb
        self.use_dirichlet = use_dirichlet
        self.dirichlet_alpha = dirichlet_alpha
        self.pin_memory = pin_memory
        self.num_workers = num_workers
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self.public_indices = public_indices

        self.batch_size = batch_size

        self.train_loaders, self.val_loaders, self.test_loaders = None, None, None
        self.train_sample_count, self.eval_sample_count, self.test_sample_count = [],[],[]
        self._init_dataloaders()

    def _init_dataloaders(self):
        if self.use_dirichlet:
            # 使用狄利克雷分布进行数据划分
            result = gen_dirichlet_loaders_with_split(
                self.data_name,
                self.data_path,
                self.n_nodes,
                self.batch_size,
                alpha=self.dirichlet_alpha,
                pin_memory=self.pin_memory,
                num_workers=self.num_workers,
                persistent_workers=self.persistent_workers,
                prefetch_factor=self.prefetch_factor,
                public_indices=self.public_indices,
            )
            # 解包返回值
            self.train_loaders, self.val_loaders, self.test_loaders, \
            self.train_sample_count, self.eval_sample_count, self.test_sample_count, \
            _, _, _ = result
        else:
            # 使用原有的固定客户端类数据划分方法
            self.train_loaders, self.val_loaders, self.test_loaders, self.train_sample_count, \
            self.eval_sample_count, self.test_sample_count = gen_random_loaders(
                self.data_name,
                self.data_path,
                self.n_nodes,
                self.batch_size,
                self.classes_per_node,
                self.LowProb,
                pin_memory=self.pin_memory,
                num_workers=self.num_workers,
                persistent_workers=self.persistent_workers,
                prefetch_factor=self.prefetch_factor,
            )

    def __len__(self):
        return self.n_nodes
