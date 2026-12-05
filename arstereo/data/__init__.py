import random
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from hydra.utils import instantiate


class EpochMixDataset(Dataset):
    """每 epoch 按 ratio 从各数据集随机采样，组成固定大小的混合数据集"""

    def __init__(self, datasets, ratios, epoch_size=50000):
        self.datasets = datasets      # list of datasets
        self.ratios = ratios          # list of floats, sum=1.0
        self.epoch_size = epoch_size
        self._resample()

    def _resample(self):
        """��个 epoch 调用，重新采样索引"""
        self.indices = []  # list of (dataset_idx, sample_idx)
        for i, (ds, ratio) in enumerate(zip(self.datasets, self.ratios)):
            n_samples = int(self.epoch_size * ratio)
            pool_size = len(ds)
            if n_samples <= pool_size:
                idx = torch.randperm(pool_size)[:n_samples].tolist()
            else:
                repeats = n_samples // pool_size
                remainder = n_samples % pool_size
                idx = list(range(pool_size)) * repeats
                idx += torch.randperm(pool_size)[:remainder].tolist()
            self.indices.extend([(i, j) for j in idx])
        random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        ds_idx, sample_idx = self.indices[index]
        return self.datasets[ds_idx][sample_idx]

    def set_epoch(self, epoch):
        """每��� epoch 开始时调用，重新���样"""
        random.seed(epoch)
        torch.manual_seed(epoch)
        self._resample()


def fetch_dataloader(cfg, dataset_cfg, dataloader_cfg, logger, return_dataset=False):
    datasets = []
    ratios = []
    for name in dataset_cfg:
        ds = instantiate(dataset_cfg[name].instance)
        logger.info(f'Reading {len(ds)} samples from {name}.')
        datasets.append(ds)
        ratios.append(dataset_cfg[name].get('ratio', None))

    if dataloader_cfg.batch_size_per_gpu:
        dataloader_cfg.param.batch_size = dataloader_cfg.batch_size_per_gpu
    else:
        gpu_num = len(cfg.gpus.split(','))
        dataloader_cfg.param.batch_size = dataloader_cfg.total_batch_size // gpu_num
    dataloader_cfg.param.num_workers = dataloader_cfg.param.batch_size

    epoch_size = cfg.get('epoch_size', None)

    dataloader = None
    if dataloader_cfg.split:
        dataloader = {}
        for name, ds in zip(dataset_cfg, datasets):
            dataloader[name] = DataLoader(ds, **dataloader_cfg.param)
    elif epoch_size and all(r is not None for r in ratios):
        # ratio-based 采样模式
        dataset = EpochMixDataset(datasets, ratios, epoch_size)
        for i, name in enumerate(dataset_cfg):
            n_samples = int(epoch_size * ratios[i])
            logger.info(f'  {name}: ratio={ratios[i]}, {n_samples} samples/epoch')
        logger.info(f'Using ratio-based sampling: {epoch_size} samples/epoch')
        logger.info(f'Reading {len(dataset)} samples from all datasets.')
        dataloader = DataLoader(dataset, **dataloader_cfg.param)
    else:
        # 原有 weight-based 逻��（向后兼容）
        for i, name in enumerate(dataset_cfg):
            w = dataset_cfg[name].get('weight', 1)
            datasets[i] = datasets[i] * w

        dataset = ConcatDataset(datasets)
        logger.info(f'Reading {len(dataset)} samples from all datasets.')
        dataloader = DataLoader(dataset, **dataloader_cfg.param)

    if return_dataset:
        return dataset, dataloader

    return dataloader
