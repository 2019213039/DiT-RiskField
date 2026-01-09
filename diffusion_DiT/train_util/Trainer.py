# trainer.py
# A complete, practical trainer for your DeepRisk diffusion training.
# Assumes your dataloader returns: inputs, targets
#   inputs: united_corners(B,300,7,5,2), speed(B,300), agent_valid(B,300), frame_id(B,)
#   targets: risk_map(B,1,320,320), frame_id(B,)
#
# You need to provide:
#   - model: DeepRiskModel (must accept forward(inputs) and internally run encoder+decoder)
#   - loss_fn: deeprisk_diffusion_loss_func(model, inputs, targets, marginal_prob, model_type, ...)
#
# This trainer supports:
#   - AMP (fp16/bf16)
#   - grad accumulation
#   - grad clipping
#   - EMA (optional)
#   - checkpoint save/resume
#   - simple logging
import os
import math
import time
import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple
import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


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


def _is_main_process() -> bool:
    # placeholder for DDP extension; for now, single process.
    return True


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
            assert name in self.shadow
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
    ckpt = {
        "model": model.state_dict(),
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
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    if ema is not None and "ema" in ckpt:
        # load shadow
        for k, v in ckpt["ema"].items():
            if k in ema.shadow:
                ema.shadow[k] = v.to(next(model.parameters()).device)
    return ckpt


# -------------------------
# Config
# -------------------------

@dataclass
class TrainConfig:
    device: str = "cuda"
    epochs: int = 50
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

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.999

    # reproducibility
    seed: int = 42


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
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_func = loss_func
        self.cfg = cfg

        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        # AMP scaler
        self.scaler = None
        self.autocast_dtype = None
        if cfg.amp and self.device.type == "cuda":
            if cfg.amp_dtype == "bf16":
                self.autocast_dtype = torch.bfloat16
                self.scaler = None  # no scaler for bf16
            else:
                self.autocast_dtype = torch.float16
                self.scaler = torch.cuda.amp.GradScaler()

        # EMA
        self.ema = EMA(self.model, decay=cfg.ema_decay) if cfg.use_ema else None

        self.epoch = 0
        self.step = 0
        self.best_val = None

        self._set_seed(cfg.seed)

        # save config
        if _is_main_process():
            os.makedirs(cfg.ckpt_dir, exist_ok=True)
            with open(os.path.join(cfg.ckpt_dir, "train_config.json"), "w") as f:
                json.dump(asdict(cfg), f, indent=2)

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
        for e in range(self.epoch, self.cfg.epochs):
            self.epoch = e
            train_log = self.train_one_epoch()

            val_log = None
            if self.cfg.do_val and self.val_loader is not None and ((e + 1) % self.cfg.val_every_epochs == 0):
                val_log = self.validate()

            # checkpointing
            if _is_main_process() and ((e + 1) % self.cfg.save_every_epochs == 0):
                self._save_epoch_ckpt(train_log, val_log)

        if _is_main_process():
            print("Training done.")

    def train_one_epoch(self) -> Dict[str, float]:
        self.model.train()
        t0 = time.time()

        running_loss = 0.0
        running_count = 0

        self.optimizer.zero_grad(set_to_none=True)

        for it, (inputs, targets) in enumerate(self.train_loader):
            inputs = _to_device(inputs, self.device)
            targets = _to_device(targets, self.device)

            # diffusion needs marginal_prob from your model's SDE
            marginal_prob = self.model.sde.marginal_prob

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

            # backward
            if self.scaler is not None:
                self.scaler.scale(loss_to_backprop).backward()
            else:
                loss_to_backprop.backward()

            # step when enough accumulation
            if (it + 1) % self.cfg.grad_accum == 0:
                if self.scaler is not None:
                    # unscale for clipping
                    if self.cfg.grad_clip_norm is not None and self.cfg.grad_clip_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.cfg.grad_clip_norm is not None and self.cfg.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                    self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)
                self.step += 1

                # EMA update after optimizer step
                if self.ema is not None:
                    self.ema.update(self.model)

            # logging
            running_loss += float(loss.detach().item())
            running_count += 1

            if _is_main_process() and (self.step % self.cfg.log_every == 0) and ((it + 1) % self.cfg.grad_accum == 0):
                avg = running_loss / max(1, running_count)
                bsz = targets["risk_map"].shape[0] if torch.is_tensor(targets["risk_map"]) else -1
                print(
                    f"[train] epoch={self.epoch+1}/{self.cfg.epochs} "
                    f"step={self.step} it={it+1}/{len(self.train_loader)} "
                    f"bs={bsz} loss={avg:.6f}"
                )
                running_loss = 0.0
                running_count = 0

        elapsed = time.time() - t0
        # last epoch avg (if not flushed)
        epoch_loss = running_loss / max(1, running_count) if running_count > 0 else float("nan")
        if _is_main_process():
            print(f"[train] epoch={self.epoch+1} done, time={elapsed:.1f}s, last_avg_loss={epoch_loss:.6f}")
        return {"last_avg_loss": epoch_loss, "epoch_time_sec": elapsed}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        # evaluate with EMA weights if available (more stable)
        backup = None
        if self.ema is not None:
            backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.ema.copy_to(self.model)

        self.model.eval()
        total = 0.0
        n = 0
        t0 = time.time()

        for inputs, targets in self.val_loader:
            inputs = _to_device(inputs, self.device)
            targets = _to_device(targets, self.device)
            marginal_prob = self.model.sde.marginal_prob

            with self._maybe_autocast():
                loss_dict, _ = self.loss_func(
                    model=self.model,
                    inputs=inputs,
                    targets=targets,
                    marginal_prob=marginal_prob,
                    model_type=self.cfg.model_type,
                )
                loss = loss_dict["risk_diffusion_loss"]

            total += float(loss.item())
            n += 1

        avg = total / max(1, n)
        elapsed = time.time() - t0
        if _is_main_process():
            print(f"[val] epoch={self.epoch+1} avg_loss={avg:.6f} time={elapsed:.1f}s")

        # restore non-EMA weights
        if backup is not None:
            self.model.load_state_dict(backup, strict=True)

        # track best
        if self.best_val is None or avg < self.best_val:
            self.best_val = avg
            if _is_main_process():
                # save best checkpoint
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
                    extra={"val_loss": avg},
                )
                print(f"[val] new best {avg:.6f} -> saved {best_path}")

        return {"val_loss": avg, "val_time_sec": elapsed}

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
        print(f"[ckpt] saved {path}")

        # keep only last K
        if self.cfg.keep_last_k is not None and self.cfg.keep_last_k > 0:
            ckpts = sorted([p for p in os.listdir(self.cfg.ckpt_dir) if p.startswith("epoch") and p.endswith(".pt")])
            if len(ckpts) > self.cfg.keep_last_k:
                to_rm = ckpts[: len(ckpts) - self.cfg.keep_last_k]
                for fn in to_rm:
                    rm_path = os.path.join(self.cfg.ckpt_dir, fn)
                    try:
                        os.remove(rm_path)
                        print(f"[ckpt] removed old {rm_path}")
                    except Exception as e:
                        print(f"[ckpt] failed to remove {rm_path}: {e}")
