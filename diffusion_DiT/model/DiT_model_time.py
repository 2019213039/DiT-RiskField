import math
import torch
import torch.nn as nn
import inspect
from timm.layers import Mlp
from timm.layers import DropPath

from diffusion_utils.sampling import dpm_sampler
from diffusion_utils.sde import SDE, VPSDE_linear

import math
import numpy as np
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed

IMAGE_SIZE = 320
PATCH_SIZE= 16 # 32 #16-sota
MAX_AGENT = 300

import torch
import torch.nn as nn
import numpy as np

class DeepRiskModel(nn.Module):
    """
    One-stop model for training/inference:
      - inputs only (dict)
      - internally: encoder -> decoder

    Expected inputs:
      Always:
        - united_corners: (B,300,7,5,2) float32
        - speed:         (B,300) float32
        - agent_valid:   (B,300) bool

      Training additionally:
        - sampled_heatmap: (B, N, D) OR (B, 1, H, W) depending on your trainer pipeline
        - diffusion_time:  (B,)  (or whatever your DiT expects)

      Inference:
        - no need sampled_heatmap; it will sample from noise.
    """
    def __init__(
        self,
        *,
        image_size: int = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        encoder_hidden_dim: int = 192,
        max_agents: int = 300,
        future_T: int = 0,
        encoder_n_heads: int = 4,
        encoder_mlp_hidden: int = 256,
        dit_depth: int = 3,
        dit_hidden_dim: int = 192,
        dit_heads: int = 6,
        dit_dropout: float = 0.1,
        model_type: str = "x_start",
        sde=VPSDE_linear(),  # VPSDE_linear() outside or pass in
    ):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size

        # ---- encoder ----
        self.encoder = NeighborRiskEncoder_corner_center_pos(
            hidden_dim=encoder_hidden_dim,
            max_agents=max_agents,
            future_T=future_T,
            n_heads=encoder_n_heads,
            mlp_hidden=encoder_mlp_hidden,
        )

        # ---- decoder ----
        # SDE
        self._sde = sde if sde is not None else VPSDE_linear()

        self.dit = DiT(
                    sde=self._sde,
                    depth=dit_depth,
                    hidden_dim=dit_hidden_dim,
                    heads=dit_heads,
                    dropout=dit_dropout,
                    model_type=model_type,
                    image_size=image_size,
                    patch_size=patch_size,
                    in_chans=1,
                    out_chans=1,
                )

        self._guidance_fn = None

    @property
    def sde(self):
        return self._sde

    def forward(self, inputs: dict):
        # ---- 1) encode neighbors ----
        cross_c, cross_kpm = self.encoder(inputs)  # (B,300,D), (B,300) True=mask

        B = cross_c.shape[0]

        if self.training:
            # you said training pipeline already prepares sampled_heatmap & diffusion_time
            if "sampled_heatmap" not in inputs or "diffusion_time" not in inputs:
                raise KeyError("Training requires inputs['sampled_heatmap'] and inputs['diffusion_time'].")

            sampled = inputs["sampled_heatmap"]
            t = inputs["diffusion_time"]
            if sampled.dim() != 4:
                raise ValueError(
                                f"After switching to official DiT PatchEmbed, sampled_heatmap must be (B,1,H,W), "
                                f"got {tuple(sampled.shape)}"
                            )
            if sampled.shape[1] != 1:
                raise ValueError(f"sampled_heatmap must be single-channel (B,1,H,W), got C={sampled.shape[1]}")
                       
            pred_img = self.dit(sampled, t, cross_c, cross_kpm=cross_kpm)  # (B,N,D)
            return {
                "score": pred_img,          # keep your naming
            }

        else:
            if "xT_prior" in inputs and inputs["xT_prior"] is not None:
                xT_img = inputs["xT_prior"]
                # 允许 (1,H,W) -> (1,1,H,W)
                if xT_img.dim() == 3:
                    xT_img = xT_img.unsqueeze(0)
                if xT_img.dim() != 4:
                    raise ValueError(f"xT_prior must be (B,1,H,W) or (1,H,W), got {tuple(xT_img.shape)}")
                if xT_img.shape[1] != 1:
                    raise ValueError(f"xT_prior must be single-channel (B,1,H,W), got C={xT_img.shape[1]}")

                # bbox mask: bbox内=1 bbox外=0（你可视化时就是这个）
                bbox_mask = (xT_img > 0.5)

                def correcting_xt_fn(xt, t, step):
                    # 强制 bbox 内像素为 1
                    one = torch.ones((), device=xt.device, dtype=xt.dtype)
                    return torch.where(bbox_mask.to(xt.device), one, xt)

            else:
                # 默认行为：生成纯随机噪声
                xT_img = torch.randn(B, 1, self.image_size, self.image_size, device=cross_c.device) * 0.5
                correcting_xt_fn = None


            x0_img = dpm_sampler(
                self.dit,
                xT_img,
                other_model_params={
                    "cross_c": cross_c,
                    # pass mask too in case your wrapper/model uses it
                    "cross_kpm": cross_kpm,
                },
                dpm_solver_params={
                    "correcting_xt_fn": correcting_xt_fn,
                },
                model_wrapper_params={
                    "classifier_fn": self._guidance_fn,
                    "classifier_kwargs": {
                        "model": self.dit,
                        "model_condition": {
                            "cross_c": cross_c,
                            "cross_kpm": cross_kpm,
                        },
                        "inputs": inputs,
                    },
                    "guidance_scale": None,
                    "guidance_type": "uncond",
                },
            )

            if x0_img.dim() != 4:
                raise ValueError(f"dpm_sampler should return (B,1,H,W) after change, got {tuple(x0_img.shape)}")
            return {
                "score": x0_img,
            }


class DiT(nn.Module):
    def __init__(
        self,
        sde,
        depth,
        hidden_dim=192,
        heads=6,
        dropout=0.1,
        mlp_ratio=4.0,
        model_type="x_start",
        in_chans: int = 1,
        out_chans: int = 1,
        image_size=320,
        patch_size=32,
    ):
        super().__init__()
        assert model_type in ["score", "x_start"], f"Unknown model type: {model_type}"
        self.model_type = model_type

        self._sde = sde
        self.marginal_prob_std = self._sde.marginal_prob_std

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.image_size = image_size
        self.patch_size = patch_size

        # ---- PatchEmbed: keep timm module, but initialize like official DiT ----
        self.x_embedder = PatchEmbed(
            img_size=image_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=hidden_dim,
            bias=True,
        )
        num_patches = self.x_embedder.num_patches

        # ---- pos_embed: EXACTLY like official DiT ----
        # fixed sin-cos embedding, stored as nn.Parameter(requires_grad=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_dim), requires_grad=False)

        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, heads, dropout, mlp_ratio) for _ in range(depth)])

        # patch_dim = patch_size * patch_size * out_chans
        # self.final_layer = FinalLayer(hidden_dim, patch_dim)
        self.final_layer = FinalLayer(hidden_dim, hidden_dim) 
        # self.conv_decoder = nn.Sequential(
        #     # 先做一次卷积，在 low-res 空间整合 patch 间信息
        #     nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        #     nn.SiLU(),
        #     # 使用 ConvTranspose 或 Upsample 还原
        #     # 如果 patch_size=16, 这里负责将 20x20 还原回 320x320
        #     nn.ConvTranspose2d(hidden_dim, out_chans, kernel_size=patch_size, stride=patch_size)
        # )
        self.conv_decoder = nn.Sequential(
            # 1. 在低分辨率空间，先用 1x1 卷积对 Transformer 输出进行非线性强化
            # 这一步不改变空间分辨率，但能增强像素级的预测自信度
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            
            # 2. PixelShuffle 上采样 (取代 Upsample/ConvTranspose)
            # 要实现 16 倍上采样，我们需要通道数变为 out_chans * 16 * 16
            # 这样可以实现“零平滑”的分辨率提升，保持边缘锐利
            nn.Conv2d(hidden_dim, out_chans * (patch_size ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(patch_size), # 此时形状变为 (B, out_chans, 320, 320)
            
            # 3. 最后的 1x1 卷积：进一步压实数值，消除空心
            # 1x1 卷积不会模糊边界，只会让 1 更像 1，0 更像 0
            nn.Conv2d(out_chans, 16, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(16, out_chans, kernel_size=1),
            nn.Sigmoid() # 强制约束在 [0, 1] 区间，增强自信度
        )
        
        self.initialize_weights()

    def initialize_weights(self):
        # 1) init linear layers xavier (official)
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(_basic_init)

        # 2) init (and freeze) pos_embed by sin-cos (official)
        grid_size = int(self.x_embedder.num_patches ** 0.5)
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size)  # (N, D) numpy
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # 3) init patch_embed like nn.Linear (official)
        # timm PatchEmbed.proj is Conv2d
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.x_embedder.proj.bias is not None:
            nn.init.constant_(self.x_embedder.proj.bias, 0)

        # 4) init timestep embedding MLP weights (official DiT uses std=0.02)
        # (你这里的 TimestepEmbedder 结构是 Linear-SiLU-Linear，对齐你自己的实现)
        if hasattr(self.t_embedder, "mlp"):
            if isinstance(self.t_embedder.mlp, nn.Sequential) and len(self.t_embedder.mlp) >= 3:
                nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
                nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # 5) zero-out adaLN modulation layers in blocks (official)
        for block in self.blocks:
            if hasattr(block, "adaLN_modulation"):
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # 6) zero-out output layers (official)
        if hasattr(self.final_layer, "adaLN_modulation"):
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        # 你的 FinalLayer 里如果叫 linear，就按官方；如果不是，至少把最后线性层置零
        if hasattr(self.final_layer, "linear"):
            nn.init.constant_(self.final_layer.linear.weight, 0)
            nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Match official DiT exactly.

        x: (B, T, patch_size**2 * C)
        imgs: (B, C, H, W)
        """
        c = self.out_chans
        p = self.x_embedder.patch_size[0]  # timm stores tuple
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x_img: torch.Tensor, t: torch.Tensor, cross_c: torch.Tensor, cross_kpm: torch.Tensor = None) -> torch.Tensor:
        """
        Keep your signature, but patch/pos are EXACTLY like official:
            x = x_embedder(x) + pos_embed
        """
        x = self.x_embedder(x_img)
        # IMPORTANT: mimic official behavior; only cast pos to x dtype/device to avoid fp16 mismatch
        x = x + self.pos_embed.to(device=x.device, dtype=x.dtype)

        y = self.t_embedder(t)

        for blk in self.blocks:
            x = blk(x, cross_c, y, cross_kpm)

        x = self.final_layer(x, y)
        # x = self.unpatchify(x)

        # 转换为 4D 空间张量
        B, L, D = x.shape
        H_p = W_p = int(L**0.5)
        x = x.transpose(1, 2).reshape(B, D, H_p, W_p)
        
        # 通过卷积头平滑输出，不再需要 unpatchify
        x = self.conv_decoder(x)

        # 这里我不改你“score/x_start”的逻辑，只保留原样
        if self.model_type == "score":
            # 如果你坚持原写法，就用你原来的；我这里只做安全广播 (B,1,1,1) 避免形状异常
            denom = self.marginal_prob_std(t).to(x.dtype)[:, None, None, None] + 1e-6
            return x / denom
        return x


def modulate(x, shift, scale):
    x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class DiTBlock(nn.Module):
    def __init__(self, dim=192, heads=6, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        mlp_hidden_dim = int(dim * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp1 = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

        # adaLN-Zero modulation for self-attn + mlp1
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True)
        )

        # --- critical: zero-init for stability (adaLN-Zero) ---
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        # cross-attn branch (kept as you wrote)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)

        self.norm4 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp2 = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

    def forward(self, x, cross_c, y, cross_kpm=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(6, dim=1)

        # self-attn
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(h, h, h, need_weights=False)[0]

        # mlp1
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp1(h)

        # cross-attn (residual)
        h = self.norm3(x)
        x = x + self.cross_attn(h, cross_c, cross_c, key_padding_mask=cross_kpm, need_weights=False)[0]

        # mlp2
        x = x + self.mlp2(self.norm4(x))
        return x


class FinalLayer(nn.Module):
    """
    Official-style DiT FinalLayer:
      x = modulate(LN(x), shift, scale)
      out = Linear(x)
    Plus: zero-init to make training stable (adaLN-Zero style).
    """
    def __init__(self, hidden_size: int, output_size: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

        self.linear = nn.Linear(hidden_size, output_size, bias=True)

        # --- adaLN-Zero init: make output near zero at start ---
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(y).chunk(2, dim=1)  # (B,D),(B,D)
        x = modulate(self.norm_final(x), shift, scale)           # (B,P,D)
        x = self.linear(x)                                      # (B,P,out)
        return x

#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class NeighborRiskEncoder(nn.Module):
    def __init__(self, hidden_dim=192, max_agents=300, future_T=0, n_heads=4, mlp_hidden=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_agents = max_agents
        self.future_T = future_T
        self.T = future_T + 1  # include current

        poly_dim = 5 * 2
        in_dim = poly_dim + 1  # + speed

        self.pre = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, hidden_dim),
        )

        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, inputs):
        """
        inputs (your saved form after batching):
        - united_corners: (B, max_agents, T, 5, 2)  OR single-sample (max_agents, T, 5, 2)
        - speed:         (B, max_agents)           OR single-sample (max_agents,)
        - agent_valid:   (B, max_agents) bool      OR single-sample (max_agents,)  True=valid, False=padding/filtered

        returns:
        - cross_c:   (B, max_agents, D)
        - cross_kpm: (B, max_agents) bool, True means mask (ignore)
        """
        united = inputs["united_corners"]
        speed = inputs["speed"]

        # ---- normalize to batched shape ----
        if united.dim() == 4:  # (M,T,5,2) -> (1,M,T,5,2)
            united = united.unsqueeze(0)
        if speed.dim() == 1:   # (M,) -> (1,M)
            speed = speed.unsqueeze(0)

        if united.dim() != 5:
            raise ValueError(f"united_corners must be (B,M,T,5,2), got {tuple(united.shape)}")
        if speed.dim() != 2:
            raise ValueError(f"speed must be (B,M), got {tuple(speed.shape)}")

        B, M, T, P, XY = united.shape
        if M != self.max_agents:
            raise ValueError(f"Expected M=max_agents={self.max_agents}, got M={M}")
        if T != self.T:
            raise ValueError(f"Expected T={self.T} (future_T+1), got T={T}")
        if P != 5 or XY != 2:
            raise ValueError(f"Expected polygon (5,2), got ({P},{XY})")

        # ---- agent_valid ----
        agent_valid = inputs.get("agent_valid", None)
        if agent_valid is None:
            agent_valid = torch.ones((B, M), device=united.device, dtype=torch.bool)
        else:
            if agent_valid.dim() == 1:
                agent_valid = agent_valid.unsqueeze(0)  # (M,) -> (1,M)
            if agent_valid.dim() != 2:
                raise ValueError(f"agent_valid must be (B,M), got {tuple(agent_valid.shape)}")
            agent_valid = agent_valid.to(device=united.device, dtype=torch.bool)

        # key padding mask for cross-attn: True means ignore
        cross_kpm = ~agent_valid  # (B,M)

        # ---- build per-time-step features ----
        poly = united.reshape(B, M, T, 10)  # (B,M,T,10)
        sp = speed.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T, -1)  # (B,M,T,1)
        feat = torch.cat([poly, sp], dim=-1)  # (B,M,T,11)

        # (optional but recommended) hard zero-out invalid agents before projection
        if cross_kpm.any():
            feat = feat.masked_fill(cross_kpm.unsqueeze(-1).unsqueeze(-1), 0.0)

        h = self.pre(feat)  # (B,M,T,D)
        h = h.squeeze(2)

        cross_c = self.out_norm(h)
        return cross_c, cross_kpm

    
class NeighborRiskEncoder_corner_center_pos(nn.Module):
    def __init__(self, hidden_dim=192, max_agents=300, future_T=0, n_heads=4, mlp_hidden=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_agents = max_agents
        self.future_T = future_T
        self.T = future_T + 1  # include current

        poly_dim = 5 * 2
        in_dim = poly_dim + 1  # + speed

        self.pre = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        
        # 空间编码维度：每个角点分配 D/4 的维度，4个点拼起来正好是 D
        self.pos_dim = hidden_dim 
        self.pos_proj = nn.Linear(self.pos_dim, hidden_dim)

        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, inputs):
        """
        inputs (your saved form after batching):
        - united_corners: (B, max_agents, T, 5, 2)  OR single-sample (max_agents, T, 5, 2)
        - speed:         (B, max_agents)           OR single-sample (max_agents,)
        - agent_valid:   (B, max_agents) bool      OR single-sample (max_agents,)  True=valid, False=padding/filtered

        returns:
        - cross_c:   (B, max_agents, D)
        - cross_kpm: (B, max_agents) bool, True means mask (ignore)
        """
        united = inputs["united_corners"]
        speed = inputs["speed"]

        # ---- normalize to batched shape ----
        if united.dim() == 4:  # (M,T,5,2) -> (1,M,T,5,2)
            united = united.unsqueeze(0)
        if speed.dim() == 1:   # (M,) -> (1,M)
            speed = speed.unsqueeze(0)

        if united.dim() != 5:
            raise ValueError(f"united_corners must be (B,M,T,5,2), got {tuple(united.shape)}")
        if speed.dim() != 2:
            raise ValueError(f"speed must be (B,M), got {tuple(speed.shape)}")

        B, M, T, P, XY = united.shape
        if M != self.max_agents:
            raise ValueError(f"Expected M=max_agents={self.max_agents}, got M={M}")
        if T != self.T:
            raise ValueError(f"Expected T={self.T} (future_T+1), got T={T}")
        if P != 5 or XY != 2:
            raise ValueError(f"Expected polygon (5,2), got ({P},{XY})")

        # ---- 1. 显式提取中心点 ----
        # 取 4 个角点的均值作为中心
        center_pts = united[:, :, 0, :4, :].mean(dim=2) # (B, M, 2)
        
        # 为中心点分配较重的编码（比如占总维度的一半）
        center_dim = self.hidden_dim // 2
        center_enc = get_continuous_2d_sincos_pos_embed(center_pts, center_dim, max_range=40.0)

        # ---- 2. 提取 4 个角点的形状信息 ----
        # 为每个角点分配较细碎的编码
        corner_pts = united[:, :, 0, :4, :] # (B, M, 4, 2)
        single_corner_dim = (self.hidden_dim - center_dim) // 4
        
        corner_embs = []
        for i in range(4):
            c_i = get_continuous_2d_sincos_pos_embed(corner_pts[:, :, i, :], single_corner_dim, max_range=40.0)
            corner_embs.append(c_i)
        
        # 拼接所有位置特征
        # 形状：[Center_Enc (D/2) | Corner1 (D/8) | Corner2 (D/8) | Corner3 (D/8) | Corner4 (D/8)]
        pos_feat = torch.cat([center_enc] + corner_embs, dim=-1) # (B, M, D)
        pos_feat = self.pos_proj(pos_feat)
        
        # ---- agent_valid ----
        agent_valid = inputs.get("agent_valid", None)
        if agent_valid is None:
            agent_valid = torch.ones((B, M), device=united.device, dtype=torch.bool)
        else:
            if agent_valid.dim() == 1:
                agent_valid = agent_valid.unsqueeze(0)  # (M,) -> (1,M)
            if agent_valid.dim() != 2:
                raise ValueError(f"agent_valid must be (B,M), got {tuple(agent_valid.shape)}")
            agent_valid = agent_valid.to(device=united.device, dtype=torch.bool)

        # key padding mask for cross-attn: True means ignore
        cross_kpm = ~agent_valid  # (B,M)

        # ---- build per-time-step features ----
        poly = united.reshape(B, M, T, 10)  # (B,M,T,10)
        sp = speed.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T, -1)  # (B,M,T,1)
        feat = torch.cat([poly, sp], dim=-1)  # (B,M,T,11)

        # (optional but recommended) hard zero-out invalid agents before projection
        if cross_kpm.any():
            feat = feat.masked_fill(cross_kpm.unsqueeze(-1).unsqueeze(-1), 0.0)

        h = self.pre(feat)  # (B,M,T,D)
        h = h.squeeze(2)
        
        # ---- 融合位置信息 ----
        # 类似于 DiT，将位置特征注入 Agent 特征
        h = h + pos_feat

        cross_c = self.out_norm(h)
        return cross_c, cross_kpm

    
def get_continuous_2d_sincos_pos_embed(pts, dim=64, max_range=40.0):
    """
    pts: (B, M, 2) 归一化前或物理坐标
    dim: 编码维度 (必须是 4 的倍数)
    max_range: 对应你 grid 的边界 (xlim/ylim)
    """
    # 1. 归一化到 [-1, 1] 或 [0, 1]
    pts = pts / max_range 
    
    half_dim = dim // 2
    # 生成频率序列
    omega = torch.arange(half_dim // 2, device=pts.device).float()
    omega /= (half_dim // 2)
    omega = 1. / (10000**omega) # (D/4,)

    # 计算 sin-cos
    # pts[..., 0:1] 是 x, pts[..., 1:2] 是 y
    out_x = pts[..., 0:1] @ omega.unsqueeze(0) # (B, M, D/4)
    out_y = pts[..., 1:2] @ omega.unsqueeze(0) # (B, M, D/4)

    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1) # (B, M, D/2)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1) # (B, M, D/2)

    return torch.cat([emb_x, emb_y], dim=-1) # (B, M, D)