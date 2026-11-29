# 周报 - 2026.11.16 - 2026.11.22
---
# 一、本周核心工作/学习内容

## 文献阅读

- 【论文】（DiffStego，相对 CRoSS 的改进隐写方法） —— [*DiffStega: Towards Universal Training-Free Coverless Image Steganography with Diffusion Models*](../../papers/week15/paper1.md)

## 基础学习

### Classifier-free Guidance（CFG）

_参考[Classifier-Free Guidance (CFG) 扩散模型详解](https://blog.csdn.net/sjtu_wyy/article/details/148595734)，配套代码实现见 [code/CFG.py](./code/CFG.py)_

#### 1. 动机：CG 的两个痛点

传统条件扩散模型把条件 $y$（如文本嵌入）与时间步 $t$ 一起输入噪声预测网络 $\epsilon_\theta(x_t, t, y)$ 来实现条件生成，但实践中常常**条件控制力不足**——生成的图像可能偏离文本描述。week13 里学的 Classifier Guidance（见 [week13 笔记](../week13-20261102/note.md)）用额外训练的分类器 $p_\phi(y|x_t)$ 的对数概率梯度把采样过程"拉"向满足条件 $y$ 的方向，解决了控制力问题，但引入了两个新代价：

- 需要**额外训练一个分类器**，增加架构与训练成本；
- 分类器必须在**带噪图像**上训练，训练不稳定——week13 已指出，干净图像上训练的普通分类器在高噪声 $x_t$ 上毫无判别力。

CFG 的核心洞察是：一个训练良好的条件扩散模型内部已经隐式包含了分类器的知识，**不需要外部分类器也能实现甚至超越 CG 的控制效果**。做法是让同一个网络联合学习条件生成与无条件生成任务，推理时混合两者的预测来强力控制条件遵循度。设计哲学是"大道至简"。

#### 2. 基础回顾

##### 2.1 扩散模型的得分匹配视角

DDPM 的本质是学习数据分布的得分函数（score function），即对数概率密度的梯度 $\nabla_{x_t} \log p(x_t)$。噪声预测网络 $\epsilon_\theta(x_t, t)$ 最小化预测噪声与真实噪声的均方误差：

\[
\mathcal{L}_{simple} = \mathbb{E}_{x_0, \epsilon, t}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right], \qquad x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon
\]

可以证明最优解满足：

\[
\epsilon_\theta^*(x_t, t) = -\sqrt{1-\bar\alpha_t}\,\nabla_{x_t}\log p(x_t)
\]

即**噪声预测器本质上是在估计（负的、带系数的）数据分布得分函数**。这正是 week14 SDE 视角里"网络预测噪声 ≡ 预测分数"的离散版本。

##### 2.2 条件扩散模型

对于条件生成 $p(x|y)$，希望模型学习条件得分 $\nabla_{x_t} \log p(x_t|y)$，训练目标相应变为：

\[
\mathcal{L}_{cond} = \mathbb{E}_{x_0, y, \epsilon, t}\left[\|\epsilon - \epsilon_\theta(x_t, t, y)\|^2\right], \qquad \epsilon_\theta^*(x_t, t, y) = -\sqrt{1-\bar\alpha_t}\,\nabla_{x_t}\log p(x_t|y)
\]

##### 2.3 Classifier Guidance 的得分分解

CG 的出发点是贝叶斯定理 $p(x_t|y) = p(y|x_t)\,p(x_t)/p(y)$，两边取对数并对 $x_t$ 求梯度：

\[
\nabla_{x_t}\log p(x_t|y) = \nabla_{x_t}\log p(y|x_t) + \nabla_{x_t}\log p(x_t)
\]

即**条件得分 = 无条件得分 + 分类器梯度项**。采样时每步用引导尺度 $s > 1$ 放大分类器梯度的影响：

\[
\hat\epsilon_{guided} = \epsilon_\theta(x_t, t) - \sqrt{1-\bar\alpha_t}\cdot s \cdot \nabla_{x_t}\log p(y|x_t)
\]

CFG 要做的，就是把分类器梯度项 $\nabla_{x_t}\log p(y|x_t)$ 从"外部分类器提供"变成"模型自己隐式提供"。

#### 3. CFG 的训练策略：条件随机丢弃

CFG 用**同一个**噪声预测网络 $\epsilon_\theta$ 同时估计条件得分 $\nabla_{x_t}\log p(x_t|y)$ 和无条件得分 $\nabla_{x_t}\log p(x_t)$。关键设计：训练时以概率 $p_{drop}$（通常 0.1~0.2）**随机丢弃条件**，把 $y$ 替换为特殊的空条件标识符 $\varnothing$（如一个可学习的空文本嵌入）。损失函数统一写成：

\[
\mathcal{L}_{CFG} = \mathbb{E}_{x_0, y, \epsilon, t, c}\left[\|\epsilon - \epsilon_\theta(x_t, t, c)\|^2\right], \qquad
c = \begin{cases} y & \text{with prob } 1-p_{drop} \\ \varnothing & \text{with prob } p_{drop} \end{cases}
\]

效果：

- $c = y$ 时，网络学习估计 $\nabla_{x_t}\log p(x_t|y)$（条件得分）；
- $c = \varnothing$ 时，网络学习估计 $\nabla_{x_t}\log p(x_t)$（无条件得分）；
- 两个任务**共享绝大部分网络参数**，是协同学习而非训练两个独立模型。

#### 4. CFG 的推理策略：混合条件与无条件预测

采样时每一步都对同一 $x_t$ 做两次前向传播，然后线性外推：

\[
\hat\epsilon_{CFG}(x_t, t, y) = \epsilon_\theta(x_t, t, \varnothing) + s\cdot\left(\epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \varnothing)\right)
\]

各项含义：

- $\epsilon_\theta(x_t, t, y)$：条件预测，朝向符合 $y$ 的样本；
- $\epsilon_\theta(x_t, t, \varnothing)$：无条件预测，朝向"平均的"、高质量但可能与 $y$ 无关的样本；
- $\epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \varnothing)$：**条件增量**，指向"在保持样本质量的同时更符合条件 $y$"的调整方向；
- $s \geq 1$：引导尺度。$s$ 越大越严格遵循条件，但可能牺牲多样性和质量（极端时模式崩溃或伪影）。

#### 5. 得分函数视角：CFG 隐式等价于分类器引导

这是 CFG 理论上最漂亮的部分。利用 2.1 节的"噪声预测 ≡ 带系数的负得分"，$\hat\epsilon_{CFG}$ 可以改写为：

\[
\hat\epsilon_{CFG} \approx -\sqrt{1-\bar\alpha_t}\left[(1-s)\,\nabla_{x_t}\log p(x_t) + s\,\nabla_{x_t}\log p(x_t|y)\right]
\]

把它看作某个隐含分布 $p_{s,CFG}(x_t|y)$ 的得分：

\[
\nabla_{x_t}\log p_{s,CFG}(x_t|y) = (1-s)\,\nabla_{x_t}\log p(x_t) + s\,\nabla_{x_t}\log p(x_t|y)
\]

对上式积分（忽略常数项）：

\[
\log p_{s,CFG}(x_t|y) = s\log p(x_t|y) + (1-s)\log p(x_t) + C = \log\left[p(x_t|y)^s\, p(x_t)^{1-s}\right] + C
\]

再用贝叶斯定理 $p(x_t|y) \propto p(y|x_t)\,p(x_t)$ 展开：

\[
p_{s,CFG}(x_t|y) \propto \left[p(y|x_t)\,p(x_t)\right]^s p(x_t)^{1-s} = p(y|x_t)^s \cdot p(x_t)
\]

**结论：CFG 混合的采样目标分布 $p(y|x)^s \cdot p(x)$ 与放大 $s$ 倍分类器项的 Classifier Guidance 完全一致。**也就是说：

- 差值项 $\epsilon_\theta(y) - \epsilon_\theta(\varnothing)$ 在隐式地估计分类器梯度 $\nabla_{x_t}\log p(y|x_t)$——尽管我们从未训练分类器。直观上：$\epsilon_\theta(\varnothing)$ 估计 $\nabla\log p(x_t)$，$\epsilon_\theta(y)$ 估计 $\nabla\log p(x_t|y) \propto \nabla\log p(y|x_t) + \nabla\log p(x_t)$，两者相减恰好"差掉"无条件项，剩下纯分类器梯度；
- $\epsilon_\theta(\varnothing)$ 项保证了基础样本质量，$s$ 控制条件服从性与多样性的权衡。

#### 6. 直观理解

- **"比较"产生控制力**：要精确控制生成遵循 $y$，模型需要理解"有 $y$ 和没有 $y$ 时结果应该有什么不同"。仅学 $p(x|y)$ 没有显式建模这种差异；直接估计"为满足 $y$ 需要做的调整"（条件增量），就能更主动、更强力地引导生成。
- **内部知识即分类器**：条件模型训练时已经隐式学到了 $p(y|x_t)$ 的知识（因为 $p(x_t|y) \propto p(y|x_t)p(x_t)$），何必再训练一个不稳定的噪声分类器？模型自己就是最好的"分类器"来源，关键在于如何把内部信息"撬动"出来。
- **"丢弃"揭示差异**：训练时随机让模型"忘记" $y$，记住时学条件得分、忘记时学无条件得分，两者之差恰好近似 CG 需要的分类器梯度，直接量化了"为了满足 $y$ 需要做出的调整"。
- **"放大"调整力度**：推理时以无条件预测为基础，加上放大到 $s>1$ 的条件增量，在保持基础质量的同时强力推向满足 $y$ 的区域。

一个形象的比喻——**"通用艺术家"与"命题画家"**：

- 无条件预测 $\epsilon_\theta(\varnothing)$ 像"通用艺术家"，知道怎么画逼真的图（遵循 $p(x)$），但不关心文字描述；
- 条件预测 $\epsilon_\theta(y)$ 像"命题画家"，努力按描述 $y$ 作画（遵循 $p(x|y)$）；
- 条件增量是"命题画家"相对"通用艺术家"需要做的特定修改；
- CFG 预测 = 让通用艺术家打底，按命题画家的修改意见以强度 $s$ 执行：$s=0$ 完全自由发挥（无条件生成），$s=1$ 完全听命题画家的（标准条件生成），$s>1$ 把修改执行得更用力（更强的条件控制）。

#### 7. 代码实现要点

CFG 几乎不需要改动 UNet 核心架构，创新在训练策略与推理技巧两处：

**条件注入机制**（标准条件扩散模型设计）：拼接（concatenation）、**交叉注意力**（最主流，如 Stable Diffusion：图像特征作 Key/Value、条件嵌入作 Query）、自适应归一化（AdaGN/AdaIN，把条件与 $t$ 经 MLP 映射到归一化层的 $\gamma, \beta$）。

**空条件表示**（CFG 的核心创新点之一）：可学习的空嵌入向量 $e_\varnothing$（最常用、效果最好）、零向量、或离散词表中的特殊 `[null]` token。要求是 $\varnothing$ 必须能正常进入条件处理机制（如交叉注意力层）。

采样循环的本质只有三行：

```python
uncond_pred = self.unet(x, t_emb, null_context)   # 无条件预测 ε(x_t, t, ∅)
cond_pred   = self.unet(x, t_emb, context)        # 条件预测 ε(x_t, t, y)
cfg_pred    = uncond_pred + guidance_scale * (cond_pred - uncond_pred)  # 混合
```

完整实现（CrossAttention + ConditionalUNet + 训练时条件随机丢弃 + DDPM/DDIM 两种带 CFG 的采样器）整理在 [code/CFG.py](./code/CFG.py)。

#### 8. 追根问底：基础条件模型为什么控制力不足

条件扩散模型理论上能按 $y$ 生成，实践中却常常"不太听话"，根源有二：

- **训练目标对条件似然 $p(y|x)$ 的优化是间接的**。$\mathcal{L}_{cond}$ 直接优化的是 $p(x_t|y)$：模型优先保证生成结果符合数据分布 $p(x)$ 且在 $y$ 条件下"看起来合理"，但没有强烈动力去最大化 $p(y|x)$。典型失败模式：提示"一只猫在草地上"，模型生成一只狗也能"蒙混过关"——因为狗在 $p(x)$ 里同样高频，图片质量高就行，模型没有动力精确区分猫和狗。
- **条件注入是"弱监督"，敌不过数据先验**。拼接/注意力/AdaGN 注入的监督信号，未必能在所有噪声水平和所有网络层上压倒模型从 $p(x)$ 学到的强先验（如数据集里狗远多于猫）；模型倾向打"安全牌"——生成符合 $y$ 大致范畴的高质量样本，而非严格遵守条件细节。

CFG 的针对性解法：**显式引入对比**（差值项直接估计并放大隐式条件似然梯度，相当于在目标中显式加入最大化 $p(y|x)$ 的驱动）；**增强条件信号**（放大 $s$ 倍的条件增量迫使样本更坚决地移向高 $p(y|x)$ 区域，克服优化"惰性"与采样"漂移"）；**利用内部知识**（用模型自身学到的 $p(x)$ 与 $p(x|y)$ 知识估计 $p(y|x)$，避开外部分类器的缺陷）。

#### 9. 与本周文献的联系

本周精读的 DiffStega（见 [文献阅读](#一本周核心工作学习内容)）采样配置里 `guidance scale = 1`：代入混合公式即 $\hat\epsilon_{CFG} = \epsilon_\theta(\varnothing) + 1\cdot(\epsilon_y - \epsilon_\varnothing) = \epsilon_y$，**等价于完全关闭条件放大、退化为标准条件采样**。我的理解是这符合隐写场景的需要：CFG 的本质是按 $s$ 放大条件增量、改变去噪轨迹的走向，带来的是"控制 vs 多样性/保真"的权衡；而 DiffStega 的加密恢复依赖 EDICT 反演轨迹的确定性可复现，任何轨迹扰动都会放大成恢复误差——所以隐藏阶段取 $s=1$ 保轨迹稳定，把"密码依赖"交给 Noise Flip 去实现。CFG 是条件生成的通用旋钮，隐写方法用不用它、怎么用它，本身就影响安全性与恢复质量的权衡。

### ControlNet

如果说 CFG 解决的是"条件要遵循得多用力"（全局强度）的问题，ControlNet 解决的是"条件本身是什么、作用在哪"的问题——文本 prompt 难以精确描述空间结构（轮廓、姿态、深度），ControlNet 让预训练扩散模型额外接受一张**像素级条件图**（Canny 边缘、深度图、人体姿态、语义分割图等）的精细控制，且生成质量不明显下降、整体和谐。

_参考[ControlNet 算法原理与代码解释](https://robot9.me/controlnet-diffusers)、[ControlNet 背后的数学原理——零卷积为什么 work？](https://zhuanlan.zhihu.com/p/644169620)，论文 [*Adding Conditional Control to Text-to-Image Diffusion Models*](https://arxiv.org/abs/2302.05543)（ICCV 2023 最佳论文），代码整理见 [code/ControlNet.py](./code/ControlNet.py)_

#### 1. 核心思想：锁定副本 + 可训练副本

ControlNet 采用一种类似微调的做法：**锁定**预训练大模型（保留从数十亿张图像学到的能力），**复制一份可训练副本**在下游小数据集上学习条件控制，两者输出相加；副本的输入输出都用**零卷积**连接，保证训练初期不破坏预训练权重。形式化：原网络块为 $h = F(x;\Theta)$，受控版本为

\[
y_c = F(x;\Theta) + \mathcal{Z}\left(F\left(x + \mathcal{Z}(c;\Theta_{z1});\Theta_{c1}\right);\Theta_{z2}\right)
\]

其中 $\mathcal{Z}(\cdot;\Theta_z)$ 是零卷积，$\Theta_{c1}$ 是 $F$ 的可训练副本。初始时零卷积输出为 0，$y_c = F(x;\Theta)$ 与原模型完全一致。

#### 2. 在 Stable Diffusion 中的结构

针对 SD UNet 的完整结构：

- **只复制 Encoder（12 个 block）+ Middle block**（结构+权重），不复制 Decoder；
- 控制条件图 $c$ 先经几层卷积（含 stride-2 下采样）嵌入为与 latent 特征同形的 feature map，**嵌入网络末层是零卷积**，然后与原 UNet 输入 $z_t$ 相加；
- 可训练副本每个 block 的输出经各自的零卷积（1×1）后，**Add 到原 UNet Decoder 对应的 skip connection** 上；
- ControlNet 输出可整体乘 conditioning_scale，用于控制影响程度；
- ControlNet 分支同样输入与原 UNet 相同的 Prompt 和 Time embedding。

#### 3. 零卷积：权重为 0 为什么还能学

常见疑问：权重为 0 → 输出为 0 → 梯度也为 0 → 网络学不到任何东西？这个推理是**错的**。以 $y = wx + b$ 为例：

\[
\frac{\partial y}{\partial w} = x, \qquad \frac{\partial y}{\partial x} = w, \qquad \frac{\partial y}{\partial b} = 1
\]

当 $w = 0$ 且 $x \neq 0$ 时：$\partial y/\partial w \neq 0$、$\partial y/\partial x = 0$、$\partial y/\partial b \neq 0$。也就是说**虽然输出恒为 0，但关于权重和偏置的梯度非零**——一次梯度下降就能让 $w$ 离开 0，随后 $\partial y/\partial x \neq 0$，零卷积逐渐"生长"为普通的非零权重卷积层。

所以零卷积本质是一种**特殊的参数初始化**：从零出发、以数据驱动的方式渐进解锁控制分支。robot9 文中的 ablation 还揭示了它的另一重价值：若没有零卷积，训练开始几个 step 后复制来的 Encoder 权重就会被控制分支的梯度破坏殆尽，要恢复语义理解能力相当于从头重训 SD——零卷积既保住了预训练语义，也让训练像普通微调一样快。

#### 4. diffusers 代码要点

diffusers 中 ControlNet 的实现分散在三处：`ControlNetModel`（结构+forward）、`UNet2DConditionModel`（残差注入）、`StableDiffusionControlNetPipeline`（推理串联）。

**ControlNetModel**：

- 输出 `ControlNetOutput(down_block_res_samples, mid_block_res_sample)`——对应 12+1 个残差特征；
- `ControlNetConditioningEmbedding`：几层 Conv2d 逐级翻倍通道、stride-2 下采样，把条件图转为 feature map，`conv_out` 用 `zero_module` 收尾；
- `from_unet(unet)`：复制 `conv_in`/`time_proj`/`down_blocks`/`mid_block` 的权重，并在每个 block 后挂一个零卷积（`controlnet_down_blocks` / `controlnet_mid_block`）；
- `forward`：`sample = conv_in(z_t) + controlnet_cond_embedding(c)` → down blocks → mid block → 各输出过零卷积 → `mid_block_res_sample * conditioning_scale`。

**UNet2DConditionModel**：`forward` 接受 `down_block_additional_residuals` / `mid_block_additional_residual`，把 ControlNet 输出逐个加到 skip connection 特征上。

**StableDiffusionControlNetPipeline**：去噪循环每步先跑 ControlNet，再把残差传给 UNet：

```python
down_block_res_samples, mid_block_res_sample = self.controlnet(
    control_model_input, t,
    encoder_hidden_states=controlnet_prompt_embeds,
    controlnet_cond=image,
    conditioning_scale=cond_scale,
)
noise_pred = self.unet(
    latent_model_input, t,
    encoder_hidden_states=prompt_embeds,
    down_block_additional_residuals=down_block_res_samples,   # 加到 skip connections
    mid_block_additional_residual=mid_block_res_sample,
)[0]
```

`guess_mode` 下 ControlNet 只吃条件图、不看 prompt（让模型自己判断条件图的语义强度），此时 `conditioning_scale` 还可以按时间步动态调整（`controlnet_keep`）。

#### 5. 训练流程

- 初始化 tokenizer / scheduler / text_encoder / vae / unet，然后 `controlnet = ControlNetModel.from_unet(unet)`（或加载已有权重）；
- **只训 ControlNet**：`vae.requires_grad_(False)`、`unet.requires_grad_(False)`、`text_encoder.requires_grad_(False)`；
- 标准扩散训练：加噪得到 noisy_latents → ControlNet 吃 `(noisy_latents, t, prompt_emb, 条件图)` → UNet 带残差预测噪声 → MSE loss（epsilon 或 v-prediction）→ 只回传更新 ControlNet；
- **空 prompt 技巧**：按比例（论文用 50%）随机把文本 prompt 置空，逼 ControlNet 从条件图本身挖掘语义信息（边缘、深度、姿态），这样在没有 prompt 时控制也能工作；
- 省显存手段：`--mixed_precision`（fp16/bf16）、`--use_8bit_adam`、`--enable_xformers_memory_efficient_attention`。

#### 6. 作者的优化探索

围绕"更轻量、更快"，作者自己也做了一组 ablation，结论反而印证了原设计的合理性：

- **ControlNet-Lite / MLP**：不用复制 Encoder，只以卷积下采样（甚至 MLP + avg pool）处理条件图，from scratch 训练。结果：prompt 合适时控制效果与原 ControlNet 相当，但 **prompt 置空后生成质量大幅下降**——空间结构能对齐，语义信息丢失（能对齐"房子/道路"的轮廓却画不对内容）。结论：**复制 Encoder 不是浪费，是为了继承预训练语义理解**；轻量结构只在"仅空间对齐"场景可行。
- **Precomputed ControlNet**：训练时逐步断开 input 和 condition 的连接，推理时只需在循环外提前执行一次 ControlNet（提速 45%），但出图质量下降，不可用。
- **Reference-Only / AdaIN**：后续方案，两个 UNet 实际复用同一个模型跑两遍，无需额外训练模型；不再强调空间对齐，这一思路后来演化出 ReferenceNet 一类结构。

#### 7. 与本周文献的联系

本周精读的 DiffStega（见 [文献阅读](#一本周核心工作学习内容)）直接用到了 ControlNet：其 RefGen 组件用**公开的 ControlNet 控制图**（一般场景 OneFormer 语义分割、人脸场景 OpenPose 姿态）引导参考图 $I_{ref}$ 的生成，使 $I_{ref}$ 与原图 $I_{ori}$ 结构相似，进而让加密图 $I_{enc}$ 继承原图的结构轮廓——"看起来自然"的代价正是结构信息公开（见论文笔记批注③）。对照来看：CFG 笔记对应 DiffStega 里 guidance scale=1 的选择，ControlNet 笔记对应它借用的空间结构注入通道——两者都是现代扩散模型可控生成的标准件，隐写方法把它们组合成"内容可控、语义可藏"的生成管线。

# 二、问题与解决

1. **问题1**：生成式隐写现有的不足是什么？
    - 如图可以看到，这种隐写方法用“生成”的方式得到stego，再保持各条件一致用“生成”的方式实现还原得到recover。现在的问题就是stego生成的质量、recover恢复的质量、中间过程的安全性三个目标的权衡。我认为recover恢复的质量决定了方法的应用边界，十分重要，未来方向可以尝试不损害安全性（保持应用场景一致）的同时，尝试提高recover质量。

<center>
    <img src="./imgs/img1.png">
</center>

# 三、下周计划

# 四、总结

从未来的研究考虑，基础学习是十分重要的。