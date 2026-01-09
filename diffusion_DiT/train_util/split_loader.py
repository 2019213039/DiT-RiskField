# split_loader.py
import os
import random
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from .dataloader import DeepRiskDataset, deeprisk_collate


def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def build_train_val_loaders(
    inputs_dir: str = "../inputs1",
    risk_dir: str = "../risk1",
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    risk_clip: Optional[Tuple[float, float]] = (0.0, 1.0),
    val_ratio: float = 0.2,
    seed: int = 42,
    max_samples: Optional[int] = None,  # --- 新增参数：限制最大样本数 ---
):
    ds = DeepRiskDataset(
        inputs_dir=inputs_dir,
        risk_dir=risk_dir,
        strict_pairing=True,
        risk_clip=risk_clip,
        risk_log_transform=False,
        return_meta=False,
    )

    # ---------- 1. 限制样本总量 ----------
    # 先获取所有可能的索引
    all_indices = list(range(len(ds)))
    
    # 如果指定了 max_samples，只取前 N 个
    if max_samples is not None and max_samples > 0:
        # 注意：这里的“前N个”是基于 Dataset.frame_ids 排序后的前N个
        all_indices = all_indices[:max_samples]

    # ---------- 2. 确定性打乱与划分 ----------
    rng = random.Random(seed)
    rng.shuffle(all_indices)

    n_val = max(1, int(len(all_indices) * val_ratio))
    val_idx = sorted(all_indices[:n_val])
    train_idx = sorted(all_indices[n_val:])

    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)

    # ---------- samplers for DDP ----------
    train_sampler = None
    val_sampler = None
    if _dist_ready():
        train_sampler = DistributedSampler(
            train_ds,
            shuffle=True,     # shuffle handled here
            drop_last=drop_last,
            seed=seed,
        )
        val_sampler = DistributedSampler(
            val_ds,
            shuffle=False,
            drop_last=False,
        )

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),   # single-gpu: True; ddp: False
        sampler=train_sampler,             # ddp: not None
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=deeprisk_collate,
        persistent_workers=(num_workers > 0),
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,               # ddp: not None -> each rank gets its shard
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=deeprisk_collate,
        persistent_workers=(num_workers > 0),
    )

    # 方便你打印检查：注意这里返回的是“frame_id 列表”，跟你原逻辑一致
    train_frame_ids = [ds.frame_ids[i] for i in train_idx]
    val_frame_ids = [ds.frame_ids[i] for i in val_idx]

    return ds, train_ds, val_ds, train_dl, val_dl, train_frame_ids, val_frame_ids
