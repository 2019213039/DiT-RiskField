from typing import Any, Callable, Dict, Tuple
import torch
import torch.nn as nn

def deeprisk_diffusion_loss_func(
    model: nn.Module,                          # DeepRiskModel or DDP(DeepRiskModel)
    inputs: Dict[str, torch.Tensor],           # conditions: united_corners/speed/agent_valid/...
    targets: Dict[str, torch.Tensor],          # targets["risk_map"]: (B,1,H,W)
    marginal_prob: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],  # model.sde.marginal_prob
    model_type: str = "x_start",               # "x_start" or "score"
    eps: float = 1e-3,
    loss_dict: Dict[str, Any] = None,
):
    """
    Diffusion training loss for DeepRisk.

    Expected:
      targets["risk_map"]: (B,1,H,W) float32
      inputs contains neighbor condition tensors.

    We will create:
      inputs["sampled_heatmap"] (tokens) and inputs["diffusion_time"] on-the-fly
    """
    if loss_dict is None:
        loss_dict = {}

    # ---- NEW: unwrap DDP for attribute access (patcher, sde, etc.) ----
    base_model = model.module if hasattr(model, "module") else model

    gt_img = targets["risk_map"]
    if gt_img.dim() != 4 or gt_img.size(1) != 1:
        raise ValueError(f"targets['risk_map'] must be (B,1,H,W), got {tuple(gt_img.shape)}")

    B, C, H, W = gt_img.shape
    device = gt_img.device
    dtype = gt_img.dtype

    # ---- sample diffusion time t ----
    # t should be float; keep dtype consistent with your pipeline
    t = torch.rand(B, device=device, dtype=dtype) * (1.0 - eps) + eps  # (B,)

    # ---- sample Gaussian noise ----
    z = torch.randn_like(gt_img)

    # ---- forward marginal: x_t = mean + std * z ----
    mean, std = marginal_prob(gt_img, t)  # mean: (B,N,D), std: (B,) or broadcastable

    # else assume already broadcastable (B,N,D) or (B,1,1)

    xt_image = mean + std * z  # (B,N,D)

    # ---- build merged inputs for model ----
    merged_inputs = {
        **inputs,
        # 你原来用 sampled_heatmap 作为 token 输入；保留
        "sampled_heatmap": xt_image,
        "diffusion_time": t,
    }

    # ---- forward (IMPORTANT: use wrapper model, not base_model) ----
    out = model(merged_inputs)

    pred_img = out["score"]
    
    # ---------------------------------------------------------------------------------------
    
    # # 获取针对当前 Batch 的权重图
    # w = get_risk_weight_map(gt_img)

    # # ---- 1. 加权 MSE 损失 (核心) ----
    # if model_type == "x_start":
    #     pixel_diff = (pred_img - gt_img).pow(2)
    # else: # score
    #     pixel_diff = (pred_img * std + z).pow(2)
        
    # # 计算加权后的平均损失
    # # 使用 sum / w.sum 确保 Loss 尺度不受稀疏性波动影响
    # weighted_mse = (pixel_diff * w).sum(dim=(1, 2, 3)) / (w.sum(dim=(1, 2, 3)) + 1e-6)
    
    # # ---- 2. 空间梯度损失 (解决 e^-alpha*x 的平滑度) ----
    # # 针对你说的 alpha 特性，梯度不一致会导致生成的线断断续续
    # dy_p = pred_img[:, :, 1:, :] - pred_img[:, :, :-1, :]
    # dx_p = pred_img[:, :, :, 1:] - pred_img[:, :, :, :-1]
    # dy_g = gt_img[:, :, 1:, :] - gt_img[:, :, :-1, :]
    # dx_g = gt_img[:, :, :, 1:] - gt_img[:, :, :, :-1]
    
    # grad_loss = (dy_p - dy_g).pow(2).mean() + (dx_p - dx_g).pow(2).mean()

    # # ---- 3. 总损失组合 ----
    # # 比例建议：1.0 (MSE) : 0.5 (Grad)
    # loss_dict["risk_diffusion_loss"] = weighted_mse.mean() + 0.5 * grad_loss
    
    # ---------------------------------------------------------------------------------------  
      
    # ---- diffusion loss ----
    if model_type == "score":
        # score(x_t,t): minimize (score*std + z)^2
        dpm_loss = (pred_img * std + z).pow(2).mean(dim=(-1, -2))  # (B,)
    elif model_type == "x_start":
        # predict x0
        dpm_loss = (pred_img - gt_img).pow(2).mean(dim=(-1, -2))  # (B,)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    loss_dict["risk_diffusion_loss"] = dpm_loss.mean()


    if torch.isnan(loss_dict["risk_diffusion_loss"]):
        raise RuntimeError("risk_diffusion_loss became NaN")

    return loss_dict, out



def deeprisk_diffusion_combine_loss_func(
    model: nn.Module,                          # DeepRiskModel or DDP(DeepRiskModel)
    inputs: Dict[str, torch.Tensor],           # conditions: united_corners/speed/agent_valid/...
    targets: Dict[str, torch.Tensor],          # targets["risk_map"]: (B,1,H,W)
    marginal_prob: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],  # model.sde.marginal_prob
    model_type: str = "x_start",               # "x_start" or "score"
    eps: float = 1e-3,
    loss_dict: Dict[str, Any] = None,
):
    """
    Diffusion training loss for DeepRisk.

    Expected:
      targets["risk_map"]: (B,1,H,W) float32
      inputs contains neighbor condition tensors.

    We will create:
      inputs["sampled_heatmap"] (tokens) and inputs["diffusion_time"] on-the-fly
    """
    if loss_dict is None:
        loss_dict = {}

    # ---- NEW: unwrap DDP for attribute access (patcher, sde, etc.) ----
    base_model = model.module if hasattr(model, "module") else model

    gt_img = targets["risk_map"]
    if gt_img.dim() != 4 or gt_img.size(1) != 1:
        raise ValueError(f"targets['risk_map'] must be (B,1,H,W), got {tuple(gt_img.shape)}")

    B, C, H, W = gt_img.shape
    device = gt_img.device
    dtype = gt_img.dtype

    # ---- sample diffusion time t ----
    # t should be float; keep dtype consistent with your pipeline
    t = torch.rand(B, device=device, dtype=dtype) * (1.0 - eps) + eps  # (B,)

    # ---- sample Gaussian noise ----
    z = torch.randn_like(gt_img)

    # ---- forward marginal: x_t = mean + std * z ----
    mean, std = marginal_prob(gt_img, t)  # mean: (B,N,D), std: (B,) or broadcastable

    # else assume already broadcastable (B,N,D) or (B,1,1)

    xt_image = mean + std * z  # (B,N,D)

    # ---- build merged inputs for model ----
    merged_inputs = {
        **inputs,
        # 你原来用 sampled_heatmap 作为 token 输入；保留
        "sampled_heatmap": xt_image,
        "diffusion_time": t,
    }

    # ---- forward (IMPORTANT: use wrapper model, not base_model) ----
    out = model(merged_inputs)

    pred_img = out["score"]
    
# ---- 2. 构建动态权重图 (Dynamic Weight Map) ----
    # 基本权重为 1，对于 GT > 0 的区域，赋予高权重 (如 10.0 到 50.0)
    # 这样可以强迫模型去拟合那 5% 的非零像素
    pos_weight = 20.0 
    weight_map = torch.ones_like(gt_img)
    weight_map[gt_img > 0.0009] = pos_weight

    # ---- 3. 计算加权扩散损失 ----
    if model_type == "x_start":
        # 预测 x0 的残差
        pixel_diff = (pred_img - gt_img).pow(2)
    else: # score 模式
        # 预测噪声的残差
        pixel_diff = (pred_img * std + z).pow(2)

    # 在空间维度上应用权重
    # 使用 .sum() / weight_map.sum() 归一化，防止不同 Batch 因风险点数量不同导致 Loss 抖动
    weighted_mse = (pixel_diff * weight_map).sum(dim=(1, 2, 3)) / (weight_map.sum(dim=(1, 2, 3)) + 1e-6)
    
    # ---- 4. 空间梯度损失 (Sobel-like Gradient Loss) ----
    # 针对风险场平滑度问题，计算相邻像素的差值
    # 这能显著解决模型输出“断断续续”的问题
    dy_p = pred_img[:, :, 1:, :] - pred_img[:, :, :-1, :]
    dx_p = pred_img[:, :, :, 1:] - pred_img[:, :, :, :-1]
    dy_g = gt_img[:, :, 1:, :] - gt_img[:, :, :-1, :]
    dx_g = gt_img[:, :, :, 1:] - gt_img[:, :, :, :-1]
    
    grad_loss = (dy_p - dy_g).pow(2).mean() + (dx_p - dx_g).pow(2).mean()

    # ---- 5. 总损失组合 ----
    # 比例建议：MSE (主导) + Gradient (细节)
    loss_dict["risk_diffusion_loss"] = weighted_mse.mean() + 0.1 * grad_loss

    if torch.isnan(loss_dict["risk_diffusion_loss"]):
        raise RuntimeError("risk_diffusion_loss became NaN")

    return loss_dict, out


