import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    """交叉注意力模块，用于融合条件信息"""
    def __init__(self, query_dim, context_dim, heads=8):
        super().__init__()
        self.heads = heads
        self.scale = (query_dim // heads) ** -0.5
        
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, query_dim, bias=False)
        self.to_out = nn.Linear(query_dim, query_dim)
        
    def forward(self, x, context):
        """x: [batch, seq_len, query_dim], context: [batch, context_seq, context_dim]"""
        batch, seq_len, _ = x.shape
        context_len = context.shape[1]
        
        # 投影到Q, K, V
        q = self.to_q(x)  # [batch, seq_len, dim]
        k = self.to_k(context)  # [batch, context_len, dim]
        v = self.to_v(context)  # [batch, context_len, dim]
        
        # 多头分割
        q = q.view(batch, seq_len, self.heads, -1).permute(0, 2, 1, 3)  # [batch, heads, seq_len, dim_head]
        k = k.view(batch, context_len, self.heads, -1).permute(0, 2, 1, 3)  # [batch, heads, context_len, dim_head]
        v = v.view(batch, context_len, self.heads, -1).permute(0, 2, 1, 3)  # [batch, heads, context_len, dim_head]
        
        # 注意力分数
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [batch, heads, seq_len, context_len]
        attn = F.softmax(attn, dim=-1)
        
        # 注意力输出
        out = torch.matmul(attn, v)  # [batch, heads, seq_len, dim_head]
        out = out.permute(0, 2, 1, 3).contiguous().view(batch, seq_len, -1)  # [batch, seq_len, dim]
        
        return self.to_out(out)

class ConditionalUNet(nn.Module):
    """
    简化的条件 UNet 模型，支持文本条件输入
    包含交叉注意力机制用于条件融合
    """
    def __init__(self, in_channels=4, context_dim=768):
        super().__init__()
        
        # 编码器部分 (下采样)
        self.enc_conv1 = nn.Conv2d(in_channels, 128, kernel_size=3, padding=1)
        self.enc_down1 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)  # 下采样
        
        self.enc_conv2 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.enc_down2 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)  # 下采样
        
        # 中间瓶颈层
        self.mid_conv1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        
        # 交叉注意力机制 (文本条件融合)
        self.cross_attn = CrossAttention(query_dim=512, context_dim=context_dim)
        
        self.mid_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        
        # 解码器部分 (上采样)
        self.dec_up1 = nn.ConvTranspose2d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1)  # 上采样
        self.dec_conv1 = nn.Conv2d(512, 256, kernel_size=3, padding=1)  # 跳跃连接
        
        self.dec_up2 = nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1)  # 上采样
        self.dec_conv2 = nn.Conv2d(256, 128, kernel_size=3, padding=1)  # 跳跃连接
        
        # 输出层
        self.out_conv = nn.Conv2d(128, in_channels, kernel_size=3, padding=1)
        
    def forward(self, x, t_emb, context):
        """
        前向传播
        Args:
            x: 输入张量 [batch, channels, height, width]
            t_emb: 时间步嵌入 [batch, time_dim]
            context: 条件上下文 (文本嵌入) [batch, seq_len, context_dim]
        """
        # 编码器路径
        x1 = F.relu(self.enc_conv1(x))
        x1 = F.relu(self.enc_down1(x1))
        
        x2 = F.relu(self.enc_conv2(x1))
        x2 = F.relu(self.enc_down2(x2))
        
        # 中间瓶颈
        x_mid = F.relu(self.mid_conv1(x2))
        
        # 交叉注意力 (条件融合)
        batch, channels, height, width = x_mid.shape
        # 将空间特征重塑为序列 [batch, height*width, channels]
        x_mid = x_mid.view(batch, channels, -1).permute(0, 2, 1)
        # 应用交叉注意力 [batch, height*width, channels]
        x_mid = self.cross_attn(x_mid, context)
        # 恢复空间维度 [batch, channels, height, width]
        x_mid = x_mid.permute(0, 2, 1).view(batch, channels, height, width)
        
        x_mid = F.relu(self.mid_conv2(x_mid))
        
        # 解码器路径 (带跳跃连接)
        x_dec = F.relu(self.dec_up1(x_mid))
        x_dec = torch.cat([x_dec, x2], dim=1)  # 跳跃连接
        x_dec = F.relu(self.dec_conv1(x_dec))
        
        x_dec = F.relu(self.dec_up2(x_dec))
        x_dec = torch.cat([x_dec, x1], dim=1)  # 跳跃连接
        x_dec = F.relu(self.dec_conv2(x_dec))
        
        # 输出层
        return self.out_conv(x_dec)

class CFGDiffusionModel(nn.Module):
    """
    完整的CFG扩散模型，包含：
    - 条件UNet
    - 时间步嵌入
    - 空条件处理
    - 训练和推理逻辑
    """
    def __init__(self, in_channels=4, time_dim=256, context_dim=768):
        super().__init__()
        
        # 时间步嵌入 (正弦位置编码)
        self.time_embed = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim)
        )
        
        # 条件UNet模型
        self.unet = ConditionalUNet(in_channels, context_dim)
        
        # 空条件嵌入 (可学习向量)
        self.null_embed = nn.Parameter(torch.randn(1, context_dim))
        
        # 训练时条件丢弃概率
        self.p_drop = 0.1  # 10%的概率丢弃条件
        
    def get_time_embedding(self, timesteps):
        """生成时间步的正弦位置嵌入"""
        half_dim = self.time_embed[0].in_features // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb
    
    def forward(self, x, timesteps, context=None):
        """
        训练时前向传播
        Args:
            x: 带噪图像 [batch, channels, H, W]
            timesteps: 时间步 [batch]
            context: 条件上下文 (文本嵌入) [batch, seq_len, context_dim]
        """
        # 1. 时间步嵌入
        t_emb = self.get_time_embedding(timesteps)
        t_emb = self.time_embed(t_emb)
        
        # 2. 条件随机丢弃 (Classifier-Free Guidance的关键)
        if context is not None:
            # 生成随机掩码: 以p_drop的概率丢弃条件
            batch_size = x.shape[0]
            mask = torch.rand(batch_size, device=x.device) < self.p_drop
            
            # 复制条件，将丢弃的位置替换为空条件
            null_context = self.null_embed.repeat(batch_size, 1, 1)  # [batch, 1, context_dim]
            context = torch.where(
                mask[:, None, None],  # 扩展维度以匹配context形状
                null_context,
                context
            )
        else:
            # 如果没有提供条件，使用空条件
            context = self.null_embed.repeat(x.shape[0], 1, 1)
        
        # 3. 通过UNet预测噪声
        return self.unet(x, t_emb, context)
    
    @torch.no_grad()
    def sample(self, noise, context, guidance_scale=7.5, num_steps=50):
        """
        使用Classifier-Free Guidance进行采样，后向采样过程是简单示例，可以参考DDPM_sample的实现，同样还可以使用DDIM等采样方式
        Args:
            noise: 初始噪声 [batch, channels, H, W]
            context: 条件上下文 (文本嵌入) [batch, seq_len, context_dim]
            guidance_scale: CFG引导尺度 (s)
            num_steps: 采样步数
        Returns:
            生成的图像
        """
        # 创建与noise相同batch大小的空条件
        null_context = self.null_embed.repeat(noise.shape[0], 1, 1)
        
        # 初始化当前图像
        x = noise
        
        # 时间步安排 (这里简化使用线性调度)
        timesteps = torch.linspace(0, 999, num_steps, device=noise.device).long()
        
        for i, t in enumerate(timesteps):
            # 为当前batch创建时间步tensor
            t_batch = torch.full((noise.shape[0],), t, device=noise.device)
            t_emb = self.get_time_embedding(t_batch)
            t_emb = self.time_embed(t_emb)
            
            # 计算无条件预测
            uncond_pred = self.unet(x, t_emb, null_context)
            
            # 计算条件预测
            cond_pred = self.unet(x, t_emb, context)
            
            # Classifier-Free Guidance混合
            # ε_cfg = ε_uncond + guidance_scale * (ε_cond - ε_uncond)
            cfg_pred = uncond_pred + guidance_scale * (cond_pred - uncond_pred)
            
            # 简化采样步骤 (DDIM)
            # 在实际实现中，这里应该使用更复杂的采样器 (如DDIM, Euler等)
            alpha = 1.0 - (t / 1000.0)  # 简化的alpha值
            x = (x - cfg_pred * (1 - alpha).sqrt()) / alpha.sqrt()
            
            # 添加噪声 (在实际采样器中可能不需要)
            if t > 0:
                z = torch.randn_like(x)
                x = x + (1 - alpha).sqrt() * z
        
        return x

    @torch.no_grad()
    def ddpm_sample(self, noise, context, guidance_scale=7.5, num_steps=50):
        """
        使用 DDPM 采样 + Classifier-Free Guidance
        """
        # 创建空条件
        null_context = self.null_embed.repeat(noise.shape[0], 1, 1)
        
        # 初始化当前图像
        x = noise
        
        # 时间步安排 (从高噪声到低噪声)
        timesteps = torch.linspace(999, 0, num_steps, device=noise.device).long()
        
        for i, t in enumerate(timesteps):
            # 为当前batch创建时间步tensor
            t_batch = torch.full((noise.shape[0],), t, device=noise.device)
            t_emb = self.get_time_embedding(t_batch)
            t_emb = self.time_embed(t_emb)
            
            # 计算无条件预测
            uncond_pred = self.unet(x, t_emb, null_context)
            
            # 计算条件预测
            cond_pred = self.unet(x, t_emb, context)
            
            # Classifier-Free Guidance混合
            cfg_pred = uncond_pred + guidance_scale * (cond_pred - uncond_pred)
            
            # =============== DDPM 采样核心 ===============
            # 计算当前时间步的 alpha_bar_t，这里直接定义alpha_bar，通过alpha_t = alpha_bar_t / alpha_bar_t_prev可以计算alpha_t，假如原始的DDPM噪声调度策略满足一定，可以得到对应的alpha_bar
            alpha_bar_t = 1.0 - (t / 1000.0)
            
            # 计算前一时间步的 alpha_bar_{t-1}
            if t > 0:
                alpha_bar_t_prev = 1.0 - ((t - 1) / 1000.0)
            else:
                alpha_bar_t_prev = 1.0
            
            # 计算 alpha_t 和 beta_t
            alpha_t = alpha_bar_t / alpha_bar_t_prev
            beta_t = 1 - alpha_t
            
            # 计算均值 μ_θ
            mean = (1 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * cfg_pred
            )
            
            # 添加噪声 (除最后一步外)
            if t > 0:
                z = torch.randn_like(x)
                sigma_t = torch.sqrt(beta_t)
                x = mean + sigma_t * z
            else:
                x = mean  # 最后一步不加噪声
            # =============== DDPM 采样结束 ===============
        
        return x

# 示例用法
if __name__ == "__main__":
    # 参数设置
    batch_size = 4
    image_channels = 4  # 潜在空间通道数
    image_size = 64     # 潜在空间大小
    context_dim = 768   # 文本嵌入维度
    seq_len = 77        # 文本序列长度
    
    # 创建模型
    model = CFGDiffusionModel(
        in_channels=image_channels,
        context_dim=context_dim
    ).cuda()
    
    # ================= 训练阶段 =================
    # 模拟输入数据
    noisy_images = torch.randn(batch_size, image_channels, image_size, image_size).cuda()
    timesteps = torch.randint(0, 1000, (batch_size,)).cuda()
    text_embeddings = torch.randn(batch_size, seq_len, context_dim).cuda()  # 文本嵌入
    
    # 前向传播 (包含条件随机丢弃)
    predicted_noise = model(noisy_images, timesteps, text_embeddings)
    
    # 计算损失 (均方误差)
    true_noise = torch.randn_like(noisy_images)
    loss = F.mse_loss(predicted_noise, true_noise)
    
    # 反向传播和优化 (这里省略)
    
    # ================= 推理阶段 =================
    # 创建初始噪声
    initial_noise = torch.randn(batch_size, image_channels, image_size, image_size).cuda()
    
    # 使用CFG采样生成图像
    generated_images = model.sample(
        noise=initial_noise,
        context=text_embeddings,  # 使用相同的文本嵌入作为条件
        guidance_scale=7.5,        # 典型的CFG尺度
        num_steps=50               # 采样步数
    )
    
    print("Generated images shape:", generated_images.shape)
