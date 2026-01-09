import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torch.utils.data import DataLoader

# 确保导入路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from model.DiT_model_time import DeepRiskModel
from train_util.loss import deeprisk_diffusion_loss_func
from train_util.dataloader import DeepRiskDataset, deeprisk_collate

# --- 核心工具：生成当前时刻的 BBOX Mask ---
def generate_frame0_bbox_prior(inputs, grid_size=320, xlim=40, ylim=40):
    device = inputs["united_corners"].device
    uc_t0 = inputs["united_corners"][:, :, 0, :, :] 
    
    x = torch.linspace(-xlim, xlim, grid_size, device=device)
    y = torch.linspace(-ylim, ylim, grid_size, device=device)
    x_mesh, y_mesh = torch.meshgrid(x, y, indexing='xy')
    points = torch.stack([x_mesh.flatten(), y_mesh.flatten()], dim=-1)
    
    def point_in_rotated_box_local(pts, boxes):
        if boxes.shape[1] == 5: boxes = boxes[:, :4, :]
        A = boxes
        B = torch.roll(A, shifts=-1, dims=1)
        AB = B - A
        AP = pts.unsqueeze(0).unsqueeze(2) - A.unsqueeze(1)
        cross = AB[..., 0].unsqueeze(1) * AP[..., 1] - AB[..., 1].unsqueeze(1) * AP[..., 0]
        return torch.all(torch.sign(cross) == torch.sign(cross[..., :1]), dim=-1).T

    B_size = uc_t0.shape[0]
    batch_masks = []
    for b in range(B_size):
        inside_mask = point_in_rotated_box_local(points, uc_t0[b])
        is_agent_valid = inputs["agent_valid"][b]
        inside_mask = inside_mask & is_agent_valid.unsqueeze(0)
        frame_mask = inside_mask.any(dim=1).float()
        batch_masks.append(frame_mask.view(1, 1, grid_size, grid_size))
        
    return torch.cat(batch_masks, dim=0)

def test_and_compare_prior(ckpt_path, inputs_dir, risk_dir, output_dir="test_comparison", top_k=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DeepRiskModel()
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    model.load_state_dict({k.replace('module.', ''): v for k, v in state_dict.items()})
    model.to(device).eval()

    test_ds = DeepRiskDataset(inputs_dir=inputs_dir, risk_dir=risk_dir, strict_pairing=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=deeprisk_collate)

    # 准备文件夹
    weird_dir = os.path.join(output_dir, "wierd")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(weird_dir, exist_ok=True)

    raw_losses, prior_losses, comparison_results = [], [], []
    # --- 新增：耗时记录列表 ---
    raw_times_ms = []
    prior_times_ms = []

    # 定义 CUDA Event 用于精确计时
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc="Testing"):
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            targets = {k: v.to(device) if torch.is_tensor(v) else v for k, v in targets.items()}
            fid = targets["frame_id"].item()
            
            # 模式 A: 原始推理
            if "xT_prior" in inputs: del inputs["xT_prior"]
            
            torch.cuda.synchronize() # 等待之前操作完成
            start_event.record()
            
            loss_dict_raw, out_raw = deeprisk_diffusion_loss_func(model, inputs, targets, model.sde.marginal_prob)
            
            end_event.record()
            torch.cuda.synchronize() # 等待推理完成
            raw_times_ms.append(start_event.elapsed_time(end_event))
            
            l_raw = loss_dict_raw["risk_diffusion_loss"].item()
            
            
            # 模式 B: 先验推理
            
            x_bbox = generate_frame0_bbox_prior(inputs)
            inputs["xT_prior"] = x_bbox
            
            torch.cuda.synchronize()
            start_event.record()
            
            loss_dict_prior, out_prior = deeprisk_diffusion_loss_func(model, inputs, targets, model.sde.marginal_prob)
            end_event.record()
            torch.cuda.synchronize()
            prior_times_ms.append(start_event.elapsed_time(end_event))
            
            l_prior = loss_dict_prior["risk_diffusion_loss"].item()
            # l_prior = loss_dict_raw["risk_diffusion_loss"].item()
            # out_prior = out_raw
            raw_losses.append(l_raw)
            prior_losses.append(l_prior)

            res = {
                "frame_id": fid,
                "loss_raw": l_raw,
                "loss_prior": l_prior,
                "bbox_img": x_bbox.cpu().numpy()[0, 0],
                "pred_raw": out_raw["score"].cpu().numpy()[0, 0],
                "pred_prior": out_prior["score"].cpu().numpy()[0, 0],
                "gt_img": targets["risk_map"].cpu().numpy()[0, 0],
                "uc": inputs["united_corners"].cpu().numpy()[0],
                "valid": inputs["agent_valid"].cpu().numpy()[0]
            }
            comparison_results.append(res)

            # --- 特殊处理: 如果 Prior 反而让 Loss 变高，直接保存到 wierd 文件夹 ---
            # if l_prior > l_raw:
            #     save_path = os.path.join(weird_dir, f"weird_F{fid}_diff{l_prior-l_raw:.5f}.png")
            #     visualize_single_comparison(res, save_path, title_prefix="WEIRD CASE")

    # --- 修改：打印汇总指标，包含耗时统计 ---
    print("\n" + "="*45)
    print(f"测试样本总数: {len(raw_losses)}")
    print("-" * 45)
    print(f"【原始推理】")
    print(f"平均 Loss: {np.mean(raw_losses):.6f}")
    print(f"平均耗时: {np.mean(raw_times_ms):.2f} ms")
    print("-" * 45)
    print(f"【先验推理 (xT Prior)】")
    print(f"平均 Loss: {np.mean(prior_losses):.6f}")
    print(f"平均耗时: {np.mean(prior_times_ms):.2f} ms")
    print("-" * 45)
    improvement = (np.mean(raw_losses) - np.mean(prior_losses)) / np.mean(raw_losses) * 100
    print(f"Loss 改善幅度: {improvement:.2f}%")
    
    # 耗时开销分析
    time_overhead = np.mean(prior_times_ms) - np.mean(raw_times_ms)
    print(f"先验引入的额外耗时: {max(0, time_overhead):.2f} ms")
    print("="*45)
    
    # --- 保存原始模型最差的 Top-K ---
    comparison_results.sort(key=lambda x: x["loss_raw"], reverse=True)
    for i in range(min(top_k, len(comparison_results))):
        item = comparison_results[i]
        save_path = os.path.join(output_dir, f"Comp_Rank{i+1}_F{item['frame_id']}.png")
        visualize_single_comparison(item, save_path)

    print(f"测试完成，结果已保存至 {output_dir}")

def visualize_single_comparison(item, save_path, title_prefix="Comparison"):
    """ 抽取的可视化逻辑，确保所有子图都包含轨迹 """
    fig, axes = plt.subplots(1, 4, figsize=(28, 7))
    plot_cfg = dict(origin='lower', extent=[-40, 40, -40, 40])
    
    axes[0].imshow(item["bbox_img"], cmap='gray', **plot_cfg)
    axes[0].set_title(f"BBOX Prior (xT)")
    
    axes[1].imshow(item["pred_raw"], cmap='jet', vmin=0, vmax=1, **plot_cfg)
    axes[1].set_title(f"Raw Pred\nLoss: {item['loss_raw']:.5f}")
    
    axes[2].imshow(item["pred_prior"], cmap='jet', vmin=0, vmax=1, **plot_cfg)
    axes[2].set_title(f"With Prior Pred\nLoss: {item['loss_prior']:.5f}")

    axes[3].imshow(item["gt_img"], cmap='jet', vmin=0, vmax=1, **plot_cfg)
    axes[3].set_title(f"GT (Frame {item['frame_id']})")

    for ax_idx in [0, 1, 2, 3]:
        ax = axes[ax_idx]
        for m in range(len(item["valid"])):
            if not item["valid"][m]: continue
            # 轨迹可视化
            #traj = item["uc"][m, :, :4, :].mean(axis=1)
            #ax.plot(traj[:, 0], traj[:, 1], color='white', linewidth=1.2, alpha=0.8, zorder=10)
            #ax.scatter(traj[-1, 0], traj[-1, 1], color='white', s=3, alpha=0.8, zorder=11)
            # 仅在 GT 叠加 BBOX 物理框
            if ax_idx == 3:
                box_pts = item["uc"][m, 0, :4, :]
                ax.add_patch(patches.Polygon(box_pts, closed=True, fill=False, 
                                             edgecolor='white', linewidth=1.0, alpha=0.7, zorder=12))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

if __name__ == "__main__":
    test_and_compare_prior(
        ckpt_path="checkpoints_deeprisk_1000*7_022_baseline/best.pt", 
        inputs_dir="./datasets/test_dataset/inputs_500",
        risk_dir="./datasets/test_dataset/risk_500",
        output_dir="test_bad_results/1000*7_022_full_posenc",
        top_k=20
    )
#      CUDA_VISIBLE_DEVICES=1 python diffusion_DiT/test_results.py