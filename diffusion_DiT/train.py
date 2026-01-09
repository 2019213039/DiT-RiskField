# diffusion_DiT/train.py
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from train_util.split_loader import build_train_val_loaders
from model.DiT_model_time import DeepRiskModel
# from model.DiT_model import DeepRiskModel

from train_util.loss import deeprisk_diffusion_combine_loss_func, deeprisk_diffusion_loss_func
from train_util.TrainerDDP import DeepRiskTrainer, TrainConfig


def _ddp_is_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _ddp_is_active() else 0


def _get_world_size() -> int:
    return dist.get_world_size() if _ddp_is_active() else 1


def _is_main() -> bool:
    return _get_rank() == 0


def setup_ddp():
    """
    torchrun will set:
      - RANK, LOCAL_RANK, WORLD_SIZE
    """
    if "RANK" not in os.environ:
        return False, 0, 0, 1  # not ddp

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ["WORLD_SIZE"])

    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
    dist.barrier()
    return True, rank, local_rank, world_size


def cleanup_ddp():
    if _ddp_is_active():
        dist.barrier()
        dist.destroy_process_group()


def main():
    # -------- DDP init --------
    ddp, rank, local_rank, world_size = setup_ddp()

    # -------- paths (train.py in diffusion_DiT; data in ../inputs, ../risk) --------
    this_dir = Path(__file__).resolve().parent            # .../quickly/diffusion_DiT
    project_root = this_dir.parent                        # .../quickly
    inputs_dir = str(project_root / "datasets" / "trainval_dataset" / "inputs")
    risk_dir = str(project_root / "datasets" / "trainval_dataset" / "risk")

    if _is_main():
        print(f"[env] ddp={ddp} world_size={world_size} rank={rank} local_rank={local_rank}")
        print(f"[data] inputs_dir={inputs_dir}")
        print(f"[data] risk_dir={risk_dir}")

    # IMPORTANT: build loaders AFTER init_process_group so split_loader can create DistributedSampler
    ds, train_ds, val_ds, train_dl, val_dl, train_ids, val_ids = build_train_val_loaders(
        inputs_dir=inputs_dir,
        risk_dir=risk_dir,
        batch_size=256, #64-sota
        val_ratio=0.2,
        seed=42,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        max_samples=None,  # limit to 1000*7 samples for quick testing
    )

    # -------- model --------
    model = DeepRiskModel()

    # move to correct device
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # wrap DDP (only if ddp)
    if ddp:
        # NOTE: find_unused_parameters depends on your graph; False is faster.
        # If you ever get "unused parameter" errors, flip to True.
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        # make .sde accessible on DDP wrapper if your Trainer/loss uses model.sde
        model.sde = model.module.sde

    # -------- train config --------
    ckpt_dir = str(project_root / "checkpoints_deeprisk_5500*7_022_baseline")
    cfg = TrainConfig(
        device=str(device),   # e.g. "cuda:0"
        epochs=1000,
        lr=1e-4,
        model_type="x_start",
        amp=True,
        amp_dtype="fp16",
        grad_accum=1,
        grad_clip_norm=1.0,
        ckpt_dir=ckpt_dir,
        use_ema=True,
        seed=42,
    )

    trainer = DeepRiskTrainer(
        model=model,
        train_loader=train_dl,
        val_loader=val_dl,
        loss_func=deeprisk_diffusion_combine_loss_func,
        cfg=cfg,
    )

    # optional resume (建议只在rank0打印，但加载权重所有rank都要做)
    # trainer.resume(str(project_root / "checkpoints_deeprisk" / "best.pt"))

    trainer.train()

    cleanup_ddp()


if __name__ == "__main__":
    main()
