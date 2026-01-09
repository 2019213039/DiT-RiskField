import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

# 复用你之前的 DDP utils (如 _reduce_mean, _unwrap_model, _to_device, EMA)
from .TrainerDDP import _reduce_mean, _unwrap_model, _to_device, EMA, save_checkpoint

from dataclasses import dataclass, field

@dataclass
class TrainConfig:
    # 基础设备配置
    device: str = "cuda"
    seed: int = 42
    
    # 训练超参数
    epochs: int = 300            # 回归映射通常 200-300 epoch 就能收敛很好
    lr: float = 2e-4             # 初始学习率
    weight_decay: float = 1e-4   # 权重衰减，防止过拟合
    
    # 梯度控制
    grad_accum: int = 1          # 梯度累积步数
    grad_clip_norm: float = 1.0  # 梯度裁剪阈值
    
    # 混合精度 (AMP)
    amp: bool = True
    amp_dtype: str = "fp16"      # 可选 "fp16" 或 "bf16"
    
    # EMA (指数移动平均)
    use_ema: bool = True
    ema_decay: float = 0.999
    
    # 路径与日志
    ckpt_dir: str = "./checkpoints"
    tb_dir: str = "./tb_logs"          # Tensorboard 日志目录
    val_output_dir: str = "./val_vis"  # 验证集可视化存储目录
    
    # 训练/验证频率控制
    log_every_steps: int = 20          # 每多少步打印一次
    save_every_epochs: int = 10        # 每多少个 epoch 保存一次权重
    do_val: bool = True                # 是否开启验证
    val_every_epochs: int = 1          # 验证频率
    keep_last_k: int = 5               # 最多保留几个历史权重文件

class ViTRiskTrainer:
    def __init__(self, model, train_loader, val_loader, loss_func, cfg):
        self.cfg = cfg
        self.loss_func = loss_func
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(cfg.device)
        self.model = model.to(self.device)
        
        self.rank = int(os.environ.get("RANK", 0))
        self.is_main = (self.rank == 0)

        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=getattr(cfg, 'weight_decay', 1e-4),
        )

        # AMP
        self.scaler = torch.cuda.amp.GradScaler() if cfg.amp else None
        
        # EMA
        self.ema = EMA(_unwrap_model(self.model), decay=cfg.ema_decay) if cfg.use_ema else None
        
        # Tensorboard
        if self.is_main:
            tb_log_dir = os.path.join(cfg.ckpt_dir, "logs")
            self.writer = SummaryWriter(log_dir=tb_log_dir)
            os.makedirs(cfg.val_output_dir, exist_ok=True)
            print(f"[Trainer] Tensorboard logs will be saved to: {tb_log_dir}")

        self.step = 0
        self.best_val = None

    def train(self):
        epoch_pbar = tqdm(range(self.cfg.epochs), disable=not self.is_main, desc="Overall Training")
        
        for epoch in epoch_pbar:
            if hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)

            # 1. Train
            train_metrics = self.train_one_epoch()
            
            # 2. Val
            val_metrics = {}
            if self.cfg.do_val and (epoch % self.cfg.val_every_epochs == 0):
                # 只有最后一个 epoch 或特定间隔保存可视化结果
                save_vis = (epoch == self.cfg.epochs - 1) or ((epoch + 1) % 50 == 0)
                val_metrics = self.validate(epoch, save_vis)

            # 3. Logging & Checkpoint (Rank 0 only)
            if self.is_main:
                # Log Epoch Metrics
                self.writer.add_scalar("Epoch/Train_Loss", train_metrics["loss"], epoch)
                self.writer.add_scalar("Epoch/Train_MSE", train_metrics["mse"], epoch)
                
                postfix = {"loss": f"{train_metrics['loss']:.5f}"}
                if val_metrics:
                    self.writer.add_scalar("Epoch/Val_MSE", val_metrics["val_mse"], epoch)
                    postfix["val_mse"] = f"{val_metrics['val_mse']:.5f}"
                
                epoch_pbar.set_postfix(postfix)
                self.writer.flush() # 确保每个 Epoch 结束数据都落盘

                # Save Best Logic
                if val_metrics and not np.isnan(val_metrics["val_mse"]):
                    if self.best_val is None or val_metrics["val_mse"] < self.best_val:
                        self.best_val = val_metrics["val_mse"]
                        save_checkpoint(os.path.join(self.cfg.ckpt_dir, "best.pt"), 
                                        self.model, self.optimizer, self.scaler, epoch, self.step, self.best_val, self.ema)

                # Periodic Save
                if (epoch + 1) % self.cfg.save_every_epochs == 0:
                    save_checkpoint(os.path.join(self.cfg.ckpt_dir, f"epoch_{epoch+1:03d}.pt"), 
                                    self.model, self.optimizer, self.scaler, epoch, self.step, self.best_val, self.ema)

        if self.is_main: self.writer.close()

    def train_one_epoch(self):
        self.model.train()
        total_loss, total_mse = 0.0, 0.0
        num_batches = len(self.train_loader)
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs = _to_device(inputs, self.device)
            targets = _to_device(targets, self.device)

            self.optimizer.zero_grad()
            
            # AMP Autocast
            with torch.amp.autocast('cuda', enabled=(self.scaler is not None)):
                loss_dict, pred = self.loss_func(self.model, inputs, targets)
                loss = loss_dict["loss"]

            # 容错：如果 Loss 为 NaN，记录并跳过更新
            if torch.isnan(loss):
                if self.is_main: print(f"\n[Warning] NaN Loss detected at step {self.step}. Skipping...")
                continue

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                # 梯度裁剪：防止 ViT 梯度爆炸，这对回归任务至关重要
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            # 更新 EMA
            if self.ema:
                self.ema.update(_unwrap_model(self.model))

            total_loss += _reduce_mean(loss).item()
            total_mse += _reduce_mean(loss_dict["mse"]).item()
            self.step += 1

        return {"loss": total_loss / num_batches, "mse": total_mse / num_batches}

    @torch.no_grad()
    def validate(self, epoch, save_vis=False):
        core = _unwrap_model(self.model)
        backup = None
        
        # EMA 切换逻辑：增加检查防止把 NaN 考入模型
        if self.ema:
            # 只有在验证时尝试切换，如果切换失败（EMA含有NaN），则回滚使用 Online 模型
            try:
                backup = {k: v.cpu().clone() for k, v in core.state_dict().items()}
                self.ema.copy_to(core)
                # 快速检查 EMA 权重是否合法
                if any(torch.isnan(p).any() for p in core.parameters()):
                    raise ValueError("EMA weights contain NaN")
            except Exception as e:
                if self.is_main: print(f"[Warning] EMA validation failed ({e}), using online model.")
                if backup: core.load_state_dict(backup)
                backup = None
        
        self.model.eval()
        total_mse = 0.0
        num_batches = len(self.val_loader)
        
        for it, (inputs, targets) in enumerate(self.val_loader):
            inputs = _to_device(inputs, self.device)
            targets = _to_device(targets, self.device)
            
            pred = self.model(inputs)
            mse = F.mse_loss(pred, targets["risk_map"])
            
            # 容错处理：如果验证也出 NaN，不要让它毁了平均值
            val_mse_val = _reduce_mean(mse).item()
            if np.isnan(val_mse_val):
                val_mse_val = 1.0 # 占位符，或者根据经验设为一个较大的常数
            
            total_mse += val_mse_val

            # Tensorboard 图片可视化 (最直观的调试工具)
            if self.is_main and save_vis and it == 0:
                # 拼接 GT 和预测图 [H, W*2]
                gt_img = targets["risk_map"][0, 0]
                pred_img = pred[0, 0].clamp(0, 1) # 强制截断到显示范围
                combined = torch.cat([gt_img, pred_img], dim=1) 
                self.writer.add_image(f"Visual/Epoch_{epoch}_Sample", combined.unsqueeze(0), epoch)

            # 保存 .npy 文件备份
            if save_vis and self.is_main and it < 10:
                fid = inputs.get("frame_id", [it])[0]
                if torch.is_tensor(fid): fid = fid.item()
                save_path = os.path.join(self.cfg.val_output_dir, f"epoch{epoch}_f{fid}.npy")
                np.save(save_path, pred[0,0].cpu().numpy())

        # 验证结束，还原权重
        if backup:
            core.load_state_dict(backup)
            
        return {"val_mse": total_mse / num_batches}