# Trainer.py
# Upgraded Trainer for DeepRisk diffusion training:
# - tqdm progress bar + prints train/val loss
# - save val predictions to ./val_output as .npy
# - DDP multi-GPU (torchrun) support (4 GPUs etc.)
#
# IMPORTANT for DDP:
#   - You should build your train_loader/val_loader with DistributedSampler outside.
#     Otherwise each rank will see the full dataset (duplicated training).
#
import os
import time
import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def _infer_and_get_pred(model_out: dict):
    """
    你的 eval forward 返回 {"score": x0_img, "pred_tokens": ...}
    这里做一个鲁棒兼容：优先 score，其次 pred / prediction
    """
    if not isinstance(model_out, dict):
        raise TypeError(f"model eval output must be dict, got {type(model_out)}")

    pred = model_out.get("score", None)
    if pred is None:
        pred = model_out.get("pred", None)
    if pred is None:
        pred = model_out.get("prediction", None)

    if pred is None:
        raise KeyError(
            f"model eval output must contain one of keys ['score','pred','prediction'], "
            f"got keys={list(model_out.keys())}"
        )

    if pred.dim() != 4 or pred.size(1) != 1:
        raise ValueError(f"pred must be (B,1,H,W), got {tuple(pred.shape)}")

    return pred
# -------------------------
# DDP utils
# -------------------------
def _ddp_env_available() -> bool:
    return ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ) and ("LOCAL_RANK" in os.environ)


def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _dist_ready() else 0


def _get_world_size() -> int:
    return dist.get_world_size() if _dist_ready() else 1


def _is_main_process() -> bool:
    return _get_rank() == 0


def _reduce_mean(t: torch.Tensor) -> torch.Tensor:
    """All-reduce mean for scalar tensor."""
    if not _dist_ready():
        return t
    tt = t.detach().clone()
    dist.all_reduce(tt, op=dist.ReduceOp.SUM)
    tt /= _get_world_size()
    return tt


def _unwrap_model(m: nn.Module) -> nn.Module:
    return m.module if hasattr(m, "module") else m


# -------------------------
# Utils
# -------------------------
def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


class EMA:
    """Exponential Moving Average of model parameters."""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self._init(model)

    def _init(self, model: nn.Module):
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[name].mul_(d).add_(p.detach(), alpha=(1.0 - d))

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.shadow[name].data)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
    epoch: int,
    step: int,
    best_metric: Optional[float],
    ema: Optional[EMA],
    extra: Optional[Dict[str, Any]] = None,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    core = _unwrap_model(model)
    ckpt = {
        "model": core.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "best_metric": best_metric,
        "extra": extra or {},
    }
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    if ema is not None:
        ckpt["ema"] = {k: v.cpu() for k, v in ema.shadow.items()}
        ckpt["ema_decay"] = ema.decay
    torch.save(ckpt, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    ema: Optional[EMA] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location)
    core = _unwrap_model(model)
    core.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    if ema is not None and "ema" in ckpt:
        for k, v in ckpt["ema"].items():
            if k in ema.shadow:
                ema.shadow[k] = v.to(next(core.parameters()).device)
    return ckpt


# -------------------------
# Config
# -------------------------
@dataclass
class TrainConfig:
    device: str = "cuda"
    epochs: int = 1000
    lr: float = 1e-4
    weight_decay: float = 0.0

    # diffusion
    model_type: str = "x_start"  # must match your DiT's model_type

    # optimization
    grad_accum: int = 1
    grad_clip_norm: float = 1.0

    # AMP
    amp: bool = True
    amp_dtype: str = "fp16"  # "fp16" or "bf16"

    # logging/checkpoint
    log_every: int = 20
    ckpt_dir: str = "./checkpoints"
    save_every_epochs: int = 1
    keep_last_k: int = 3

    # validation
    do_val: bool = True
    val_every_epochs: int = 1

    # save val outputs
    save_val_outputs: bool = True
    val_output_dir: str = "./val_output"

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.999

    # reproducibility
    seed: int = 42
    
    tb_dir: str = "./tb_logs"


# -------------------------
# Trainer
# -------------------------
class DeepRiskTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        loss_func,  # callable
        cfg: TrainConfig,
    ):
        self.cfg = cfg
        self.loss_func = loss_func
        self.train_loader = train_loader
        self.val_loader = val_loader

        # --- DDP init if torchrun env detected ---
        self.ddp = False
        self.rank = 0
        self.world_size = 1
        self.local_rank = 0
        
        if _is_main_process():
            os.makedirs(cfg.ckpt_dir, exist_ok=True)
            with open(os.path.join(cfg.ckpt_dir, "train_config.json"), "w") as f:
                json.dump(asdict(cfg), f, indent=2)
        if _is_main_process():
            os.makedirs(self.cfg.tb_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=self.cfg.tb_dir)
        else:
            self.writer = None

        if _ddp_env_available() and not _dist_ready():
            dist.init_process_group(backend="nccl")
            self.ddp = True
            self.rank = _get_rank()
            self.world_size = _get_world_size()
            self.local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(self.local_rank)

        # device
        if torch.cuda.is_available():
            if self.ddp:
                self.device = torch.device(f"cuda:{self.local_rank}")
            else:
                self.device = torch.device(cfg.device)
        else:
            self.device = torch.device("cpu")

        # seed (make different ranks different but deterministic)
        self._set_seed(cfg.seed + self.rank)

        # model -> device
        self.model = model.to(self.device)

        # wrap DDP
        if self.ddp:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=True,  # safer with conditional paths
            )

        # optimizer
        self.optimizer = torch.optim.AdamW(
            _unwrap_model(self.model).parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        # AMP scaler
        self.scaler = None
        self.autocast_dtype = None
        if cfg.amp and self.device.type == "cuda":
            if cfg.amp_dtype == "bf16":
                self.autocast_dtype = torch.bfloat16
                self.scaler = None
            else:
                self.autocast_dtype = torch.float16
                self.scaler = torch.cuda.amp.GradScaler()

        # EMA (track core model params)
        self.ema = EMA(_unwrap_model(self.model), decay=cfg.ema_decay) if cfg.use_ema else None

        self.epoch = 0
        self.step = 0
        self.best_val = None

        # dirs
        if _is_main_process():
            os.makedirs(cfg.ckpt_dir, exist_ok=True)
            with open(os.path.join(cfg.ckpt_dir, "train_config.json"), "w") as f:
                json.dump(asdict(cfg), f, indent=2)

        if cfg.save_val_outputs:
            os.makedirs(cfg.val_output_dir, exist_ok=True)

    def _set_seed(self, seed: int):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def resume(self, ckpt_path: str):
        ckpt = load_checkpoint(
            ckpt_path,
            self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            ema=self.ema,
            map_location="cpu",
        )
        self.epoch = ckpt.get("epoch", 0)
        self.step = ckpt.get("step", 0)
        self.best_val = ckpt.get("best_metric", None)
        if _is_main_process():
            print(f"[resume] epoch={self.epoch} step={self.step} best_val={self.best_val}")

    def _maybe_autocast(self):
        if self.autocast_dtype is None:
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def train(self):
            """
            只保留一个 epoch 级别 tqdm（rank0）。
            每个 epoch 结束更新一次 postfix：train_loss / val_mse / time
            最后一个 epoch：保存 val_output + train_output
            """
            # epoch-level tqdm only on main
            epoch_iter = range(self.epoch, self.cfg.epochs)
            epoch_pbar = tqdm(
                epoch_iter,
                disable=not _is_main_process(),
                desc="epochs",
                total=(self.cfg.epochs - self.epoch),
            )

            for e in epoch_pbar:
                self.epoch = e

                # if you use DistributedSampler, set_epoch improves shuffle
                if self.ddp:
                    sampler = getattr(self.train_loader, "sampler", None)
                    if sampler is not None and hasattr(sampler, "set_epoch"):
                        sampler.set_epoch(e)

                t0 = time.time()
                train_log = self.train_one_epoch()
                train_time = time.time() - t0

                val_log = None
                do_val = (self.cfg.do_val and self.val_loader is not None and ((e + 1) % self.cfg.val_every_epochs == 0))
                if do_val:
                    # 只有最后一个 epoch 才保存 val 输出
                    save_val = bool(getattr(self.cfg, "save_val_outputs", False)) and ((e + 1) == self.cfg.epochs)
                    val_log = self.validate(save_outputs=save_val)
                # if _is_main_process():
                #     _clear_terminal()
                # checkpoint
                if _is_main_process() and ((e + 1) % self.cfg.save_every_epochs == 0):
                    self._save_epoch_ckpt(train_log, val_log)
                    
                if _is_main_process() and (self.writer is not None):
                    # epoch index: 用 e+1 更直观
                    self.writer.add_scalar("loss/train", float(train_log.get("train_loss", float("nan"))), e + 1)
                    if val_log is not None:
                        # 你当前 validate 返回 val_mse
                        self.writer.add_scalar("loss/val", float(val_log.get("val_mse", float("nan"))), e + 1)
                    self.writer.flush()  
                # epoch-level clean logging
                if _is_main_process():
                    postfix = {
                        # "e": f"{e+1}/{self.cfg.epochs}",
                        "train": f"{train_log.get('train_loss', float('nan')):.4f}",
                        "t(s)": f"{train_time:.2f}",
                    }
                    if val_log is not None:
                        # 你validate返回 val_mse
                        postfix["val"] = f"{val_log.get('val_mse', float('nan')):.4f}"
                    epoch_pbar.set_postfix(postfix)

            # 最后一个 epoch：保存 train_output（eval + dpmsolver 完整去噪）
            save_train = bool(getattr(self.cfg, "save_train_outputs", True))
            if save_train:
                self._maybe_save_outputs_on_loader(
                    loader=self.train_loader,
                    out_dir=getattr(self.cfg, "train_output_dir", "./train_output"),
                    tag="train_output",
                    use_ema=True,   # 你如果不想用EMA输出，改 False
                )

            if _is_main_process():
                print("Training done.")

            if _is_main_process() and (self.writer is not None):
                self.writer.close()
            
            # clean up
            if self.ddp and _dist_ready():
                import torch.distributed as dist
                dist.barrier()
                dist.destroy_process_group()

    def train_one_epoch(self) -> dict:
        """
        不再开 tqdm；只做纯训练。
        """
        self.model.train()
        t0 = time.time()

        running = 0.0
        running_n = 0

        self.optimizer.zero_grad(set_to_none=True)

        for it, (inputs, targets) in enumerate(self.train_loader, 1):
            inputs = _to_device(inputs, self.device)
            targets = _to_device(targets, self.device)

            marginal_prob = _unwrap_model(self.model).sde.marginal_prob

            with self._maybe_autocast():
                loss_dict, _ = self.loss_func(
                    model=self.model,
                    inputs=inputs,
                    targets=targets,
                    marginal_prob=marginal_prob,
                    model_type=self.cfg.model_type,
                )
                loss = loss_dict["risk_diffusion_loss"]
                loss_to_backprop = loss / max(1, self.cfg.grad_accum)

            if self.scaler is not None:
                self.scaler.scale(loss_to_backprop).backward()
            else:
                loss_to_backprop.backward()

            do_step = (it % self.cfg.grad_accum == 0)
            if do_step:
                if self.scaler is not None:
                    if self.cfg.grad_clip_norm and self.cfg.grad_clip_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            _unwrap_model(self.model).parameters(), self.cfg.grad_clip_norm
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.cfg.grad_clip_norm and self.cfg.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            _unwrap_model(self.model).parameters(), self.cfg.grad_clip_norm
                        )
                    self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)
                self.step += 1

                if self.ema is not None:
                    self.ema.update(_unwrap_model(self.model))

            # global mean loss for stable epoch metric
            loss_mean = _reduce_mean(loss.detach()).item()
            running += loss_mean
            running_n += 1

        elapsed = time.time() - t0
        epoch_avg = running / max(1, running_n)

        return {"train_loss": float(epoch_avg), "epoch_time_sec": elapsed}

    @torch.no_grad()
    def validate(self, save_outputs: bool = False) -> dict:
        """
        不开 tqdm；只做纯验证。
        save_outputs=True 时（仅最后一个epoch调用）才会保存 val 去噪结果到 cfg.val_output_dir
        """
        # EMA eval: copy EMA weights into core model
        backup = None
        core = _unwrap_model(self.model)
        if self.ema is not None:
            backup = {k: v.detach().clone() for k, v in core.state_dict().items()}
            self.ema.copy_to(core)

        self.model.eval()
        t0 = time.time()

        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        if save_outputs and _is_main_process():
            # rank0 打个提示就好
            print(f"[epoch {self.epoch+1}] saving val outputs -> {self.cfg.val_output_dir}")

        if save_outputs:
            os.makedirs(self.cfg.val_output_dir, exist_ok=True)

        total_mse = 0.0
        n = 0

        for it, (inputs, targets) in enumerate(self.val_loader, 1):
            inputs = _to_device(inputs, self.device)
            targets = _to_device(targets, self.device)

            gt = targets["risk_map"]  # (B,1,H,W)

            with self._maybe_autocast():
                out = self.model(inputs)  # eval分支：dpmsolver去噪
            pred = _infer_and_get_pred(out)

            mse = F.mse_loss(pred.float(), gt.float(), reduction="mean")
            mse_mean = _reduce_mean(mse.detach()).item()

            total_mse += mse_mean
            n += 1

            if save_outputs:
                # 每个 rank 保存自己那份（通常 DistributedSampler 已分片）
                if "frame_id" in inputs:
                    frame_ids = inputs["frame_id"].detach().cpu().numpy().tolist()
                elif "frame_id" in targets:
                    frame_ids = targets["frame_id"].detach().cpu().numpy().tolist()
                else:
                    frame_ids = [rank * 10**9 + (it * 10**6 + b) for b in range(pred.shape[0])]

                pred_np = pred.detach().float().cpu().numpy()  # (B,1,H,W)
                for b in range(pred_np.shape[0]):
                    fid = int(frame_ids[b])
                    fn = f"frame{fid}.npy"
                    # 如果你担心 collision（比如 val_loader 没用 DistributedSampler）
                    # fn = f"frame{fid}_rank{rank}.npy"
                    np.save(os.path.join(self.cfg.val_output_dir, fn), pred_np[b, 0])

        avg_mse = total_mse / max(1, n)
        elapsed = time.time() - t0

        # if _is_main_process():
        #     print(f"[epoch {self.epoch+1}] val_mse={avg_mse:.6f} time={elapsed:.2f}s (world_size={world_size})")

        # restore non-EMA weights
        if backup is not None:
            core.load_state_dict(backup, strict=True)

        # best based on val_mse
        if _is_main_process():
            if self.best_val is None or avg_mse < self.best_val:
                self.best_val = avg_mse
                best_path = os.path.join(self.cfg.ckpt_dir, "best.pt")
                save_checkpoint(
                    best_path,
                    self.model,
                    self.optimizer,
                    self.scaler,
                    epoch=self.epoch,
                    step=self.step,
                    best_metric=self.best_val,
                    ema=self.ema,
                    extra={"val_mse": avg_mse},
                )
                #print(f"[val] new best {avg_mse:.6f} -> saved {best_path}")

        return {"val_mse": float(avg_mse), "val_time_sec": elapsed}

    @torch.no_grad()
    def _maybe_save_outputs_on_loader(self, loader, out_dir: str, tag: str, use_ema: bool = True):
        """
        用 eval() 的 dpmsolver 完整去噪，把某个 loader（train_loader）上的输出保存下来。
        只建议在最后一个 epoch 调用。
        """
        os.makedirs(out_dir, exist_ok=True)

        # EMA weights for saving outputs（可选）
        backup = None
        core = _unwrap_model(self.model)
        if use_ema and (self.ema is not None):
            backup = {k: v.detach().clone() for k, v in core.state_dict().items()}
            self.ema.copy_to(core)

        self.model.eval()

        rank = int(os.environ.get("RANK", "0"))
        # if _is_main_process():
        #     print(f"[save] {tag}: dumping outputs on rank-shards -> {out_dir}")

        for it, (inputs, targets) in enumerate(loader, 1):
            inputs = _to_device(inputs, self.device)

            with self._maybe_autocast():
                out = self.model(inputs)
            pred = _infer_and_get_pred(out)

            if "frame_id" in inputs:
                frame_ids = inputs["frame_id"].detach().cpu().numpy().tolist()
            elif isinstance(targets, dict) and ("frame_id" in targets):
                frame_ids = targets["frame_id"].detach().cpu().numpy().tolist()
            else:
                frame_ids = [rank * 10**9 + (it * 10**6 + b) for b in range(pred.shape[0])]

            pred_np = pred.detach().float().cpu().numpy()
            for b in range(pred_np.shape[0]):
                fid = int(frame_ids[b])
                fn = f"frame{fid}.npy"
                np.save(os.path.join(out_dir, fn), pred_np[b, 0])

        # restore weights
        if backup is not None:
            core.load_state_dict(backup, strict=True)

        # if _is_main_process():
        #     print(f"[save] {tag}: done.")

    def _save_epoch_ckpt(self, train_log: Dict[str, float], val_log: Optional[Dict[str, float]]):
        name = f"epoch{self.epoch+1:04d}.pt"
        path = os.path.join(self.cfg.ckpt_dir, name)

        extra = {"train": train_log}
        if val_log is not None:
            extra["val"] = val_log

        save_checkpoint(
            path,
            self.model,
            self.optimizer,
            self.scaler,
            epoch=self.epoch,
            step=self.step,
            best_metric=self.best_val,
            ema=self.ema,
            extra=extra,
        )
        #print(f"[ckpt] saved {path}")

        # keep only last K
        if self.cfg.keep_last_k is not None and self.cfg.keep_last_k > 0:
            ckpts = sorted([p for p in os.listdir(self.cfg.ckpt_dir) if p.startswith("epoch") and p.endswith(".pt")])
            if len(ckpts) > self.cfg.keep_last_k:
                to_rm = ckpts[: len(ckpts) - self.cfg.keep_last_k]
                for fn in to_rm:
                    rm_path = os.path.join(self.cfg.ckpt_dir, fn)
                    try:
                        os.remove(rm_path)
                        #print(f"[ckpt] removed old {rm_path}")
                    except Exception as e:
                        print(f"[ckpt] failed to remove {rm_path}: {e}")

def _clear_terminal():
    # Windows 用 cls，Linux/macOS 用 clear
    os.system("cls" if os.name == "nt" else "clear")