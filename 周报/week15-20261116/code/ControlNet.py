"""
ControlNet 参考实现整理

参考:
- 论文: Adding Conditional Control to Text-to-Image Diffusion Models (ICCV 2023 最佳论文)
  https://arxiv.org/abs/2302.05543
- diffusers 官方实现: ControlNetModel / UNet2DConditionModel / StableDiffusionControlNetPipeline
- 详解文章: ControlNet 算法原理与代码解释 (robot9.me/controlnet-diffusers)

核心数据流 (对应笔记中的公式):
    y_c = F(x; Θ) + Z( F( x + Z(c; Θ_z1); Θ_c1 ); Θ_z2 )
    - F: 锁定的预训练 UNet block (结构+权重原样保留)
    - Θ_c1: F 深拷贝出的可训练副本, 唯一被训练的部分
    - Z: 零卷积 (1x1 卷积, 权重和 bias 全部初始化为 0)
    - c: 控制条件图 (Canny 边缘 / 深度 / 人体姿态 / 语义分割 ...)
    - 可训练副本每个 block 的输出经零卷积后, Add 到原 UNet Decoder 对应的 skip connection

本文件分两部分:
1. 与 diffusers 一致的零卷积与条件嵌入实现 (摘自 diffusers.models.controlnet)
2. 用 toy block 演示 "复制权重 + 冻结主干 + skip connection 注入" 的完整流程,
   并给出训练/采样循环骨架。真实 SD 环境下请直接使用 diffusers 的 ControlNetModel。
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. 零卷积与条件嵌入 (与 diffusers 实现一致)
# ============================================================


def zero_module(module):
    """零卷积的核心: 将模块所有参数初始化为 0。
    训练开始时输出恒为 0 -> 不破坏预训练模型;
    但梯度 dL/dW = dL/dy * x 在 x != 0 时非零 -> 权重能从 0 逐渐生长。
    (zero conv 本质是一种特殊的参数初始化方式)"""
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ControlNetConditioningEmbedding(nn.Module):
    """条件图嵌入: 把控制条件图转为与 latent 特征对齐的 feature map。
    通道 (16, 32, 96, 256) 逐级翻倍, stride=2 卷积下采样;
    末层用零卷积输出, 训练初始时对主干零扰动。(摘自 diffusers.models.controlnet)"""

    def __init__(
        self,
        conditioning_embedding_channels: int,
        conditioning_channels: int = 3,
        block_out_channels=(16, 32, 96, 256),
    ):
        super().__init__()
        self.conv_in = nn.Conv2d(conditioning_channels, block_out_channels[0], kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([])
        for i in range(len(block_out_channels) - 1):
            channel_in = block_out_channels[i]
            channel_out = block_out_channels[i + 1]
            self.blocks.append(nn.Conv2d(channel_in, channel_in, kernel_size=3, padding=1))
            self.blocks.append(nn.Conv2d(channel_in, channel_out, kernel_size=3, padding=1, stride=2))
        self.conv_out = zero_module(
            nn.Conv2d(block_out_channels[-1], conditioning_embedding_channels, kernel_size=3, padding=1)
        )

    def forward(self, conditioning):
        embedding = self.conv_in(conditioning)
        embedding = F.silu(embedding)
        for block in self.blocks:
            embedding = block(embedding)
            embedding = F.silu(embedding)
        return self.conv_out(embedding)


# ============================================================
# 2. toy 版演示: 可训练副本 + 零卷积 + skip connection 注入
# ============================================================


class ToyUNetBlock(nn.Module):
    """toy 版 UNet block (真实 SD UNet down_block = ResNet + Transformer)。
    返回 (本层输出, 供 skip connection 的特征), 接口对齐 diffusers。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.to_temb = nn.Linear(128, out_ch)

    def forward(self, x, temb):
        h = self.conv(x) + self.to_temb(temb)[..., None, None]
        return h, h


class ToyUNet(nn.Module):
    """toy 版 UNet: 2 个 encoder block + 1 个 mid + 2 个 decoder (skip connection)。
    结构仅用于演示 ControlNet 的注入方式, 并非真实 SD UNet。"""

    def __init__(self, base_ch=64):
        super().__init__()
        self.conv_in = nn.Conv2d(4, base_ch, kernel_size=3, padding=1)
        self.enc1 = ToyUNetBlock(base_ch, base_ch)
        self.enc2 = ToyUNetBlock(base_ch, base_ch * 2)
        self.mid = ToyUNetBlock(base_ch * 2, base_ch * 2)
        self.dec1 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=3, padding=1)  # cat(skip)
        self.dec2 = nn.Conv2d(base_ch * 3, base_ch, kernel_size=3, padding=1)
        self.conv_out = nn.Conv2d(base_ch, 4, kernel_size=3, padding=1)

    def forward(self, x, temb, down_residuals=(None, None), mid_residual=None):
        # encoder
        s1, r1 = self.enc1(self.conv_in(x), temb)
        s2, r2 = self.enc2(s1, temb)
        # ControlNet 的输出 Add 到 skip connection
        # (真实实现在 UNet2DConditionModel.forward 中逐个相加)
        if down_residuals[0] is not None:
            r1 = r1 + down_residuals[0]
        if down_residuals[1] is not None:
            r2 = r2 + down_residuals[1]
        # mid
        m, _ = self.mid(s2, temb)
        if mid_residual is not None:
            m = m + mid_residual
        # decoder: skip connection
        d1 = self.dec1(torch.cat([m, r2], dim=1))
        d2 = self.dec2(torch.cat([d1, r1], dim=1))
        return self.conv_out(d2)


class ToyControlNet(nn.Module):
    """对应 diffusers 的 ControlNetModel.from_unet(unet):
    - 深拷贝结构并复制权重得到可训练副本
    - 每个 block 输出后接一个零卷积 (controlnet_down_blocks / controlnet_mid_block)"""

    def __init__(self, unet: ToyUNet, cond_channels=3):
        super().__init__()
        # 可训练副本: 结构复制 + 权重复制
        # (真实实现: controlnet.conv_in.load_state_dict(unet.conv_in.state_dict()) 等)
        self.conv_in = copy.deepcopy(unet.conv_in)
        self.enc1 = copy.deepcopy(unet.enc1)
        self.enc2 = copy.deepcopy(unet.enc2)
        self.mid = copy.deepcopy(unet.mid)

        # 条件嵌入 (真实实现 block_out_channels=(16,32,96,256), 输出零卷积到 320 通道)
        self.cond_embedding = ControlNetConditioningEmbedding(
            conditioning_embedding_channels=64, block_out_channels=(16, 32, 64)
        )

        # 每个 block 输出对应一个零卷积 (1x1)
        self.zero_conv1 = zero_module(nn.Conv2d(64, 64, kernel_size=1))
        self.zero_conv2 = zero_module(nn.Conv2d(128, 128, kernel_size=1))
        self.zero_conv_mid = zero_module(nn.Conv2d(128, 128, kernel_size=1))

    def forward(self, x, temb, prompt_emb, control_image):
        # 条件嵌入后与原输入相加 (真实实现: sample = sample + controlnet_cond)
        h = self.conv_in(x) + self.cond_embedding(control_image)

        # prompt_emb 在真实实现中经交叉注意力注入各 block, toy 版省略
        r1, _ = self.enc1(h, temb)
        r1 = self.zero_conv1(r1)          # 过零卷积后才是给 UNet 的输出
        r2, _ = self.enc2(r1, temb)
        r2 = self.zero_conv2(r2)
        m, _ = self.mid(r2, temb)
        m = self.zero_conv_mid(m)

        # 真实实现返回 ControlNetOutput(down_block_res_samples, mid_block_res_sample)
        return [r1, r2], m


def time_embedding(t, dim=128):
    """正弦时间嵌入 (简化版)"""
    half = dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half) / (half - 1))
    args = t[:, None].float() * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def demo():
    torch.manual_seed(0)
    unet = ToyUNet()
    controlnet = ToyControlNet(unet)

    # ---- 训练配置: 只训 controlnet (对应 train_controlnet.py) ----
    # 真实训练: vae / unet / text_encoder 全部 requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.train()
    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=1e-2)  # toy 演示用大 lr, 真实训练 ~1e-5

    # ---- 训练步 (对应 train_controlnet.py 的核心循环) ----
    latents = torch.randn(2, 4, 16, 16)              # vae.encode 得到的 latent
    control_image = torch.randn(2, 3, 64, 64)        # 控制条件图 (canny/深度/姿态/分割...)
    t = torch.randint(0, 1000, (2,))
    noise = torch.randn_like(latents)
    noisy_latents = latents + noise * (t[:, None, None, None] / 1000.0)  # 简化加噪
    prompt_emb = torch.randn(2, 77, 768)             # text_encoder 输出
    # 训练技巧: 论文中以 50% 概率把 prompt 置空, 逼 ControlNet 从条件图里学语义
    # if random.random() < 0.5: prompt_emb = torch.zeros_like(prompt_emb)

    down_res, mid_res = controlnet(noisy_latents, time_embedding(t), prompt_emb, control_image)
    # 训练前: 零卷积保证 ControlNet 输出全 0, UNet 行为与原模型完全一致
    print("训练前 ControlNet 输出最大值 (应为 0):", down_res[0].abs().max().item())

    pred = unet(noisy_latents, time_embedding(t), down_residuals=down_res, mid_residual=mid_res)
    loss = F.mse_loss(pred, noise)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # 一步之后: 输出不再为零 —— 验证 "权重为 0 但梯度不为 0, 零卷积能从零生长"
    down_res2, _ = controlnet(noisy_latents, time_embedding(t), prompt_emb, control_image)
    print("一步更新后 ControlNet 输出最大值 (非 0):", down_res2[0].abs().max().item())

    # ---- 采样步: ControlNet 在去噪循环里每步都要执行 ----
    x = torch.randn(2, 4, 16, 16)
    for t_now in range(999, 0, -100):
        temb = time_embedding(torch.full((2,), t_now))
        down_res, mid_res = controlnet(x, temb, prompt_emb, control_image)
        # 真实 pipeline 中 conditioning_scale 可整体调节控制强度
        pred = unet(x, temb, down_residuals=down_res, mid_residual=mid_res)
        x = x - 0.1 * pred  # toy 去噪步
    print("采样完成:", x.shape)


if __name__ == "__main__":
    demo()
