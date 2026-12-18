# ZTL-20｜系统｜减少注意力的内存搬运

> **核心命题**：长文本注意力必须解决显存搬运瓶颈，策略是利用片上 SRAM 的十倍带宽优势把百 GB 中间方阵分块留在芯片内部。预填期靠 FlashAttention 在线重缩放消除平方级显存读写，这在 `Qwen3.8-27B` 与 `Kimi K3` 线性层中同构为分块状态递推；解码期靠 Flash-Decoding 沿序列维切分唤醒闲置流处理器；潜空间架构则靠 FlashMLA 矩阵吸收将低强度搬运转化为高强度矩阵乘。
>
> **使用方式与先修要求**：本篇位列 L5 推理系统层第 2 篇。读者可先回顾第 01、05、06 篇的屋顶线模型与在线 Softmax 基础，正文承接 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md) 的现代注意力演进与 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md) 的分页混批调度。全篇围绕 H100 跑 `64K～262K` 长上下文遇到的四道访存墙逐章推进，以 `Qwen3.8-27B`（下文称案例模型）为主轴并与 DeepSeek / Kimi 对照。容量与读写流量由公开配置实算，解码带宽利用率、MFU、耗时与吞吐为建模设定示意。规格核对于 2026 年 11 月。
>
> **动手实践**：第 2 章提供 35 行分块因果 FlashAttention 零误差核验脚本；第 3 章提供 `Qwen3.8-27B` 解码期 `Split-K=16` 局部三元组结合律归约代码；第 4 章提供 `FlashMLA` 矩阵吸收与算术强度核算脚本。

**主线位置**：本篇承接 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md) 的显存碎片与队头阻塞消除，转向单个算子的 I/O 墙垒：现代注意力内核通过片上分块、Split-K 结合律与矩阵吸收，把中间方阵的显存往返从百 GB 级压至每词几 MB，释放十倍片上带宽红利。下一篇 [ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md) 将转向压缩单元素位宽的低比特量化。

## 导读 · 先给结论

- **朴素长文本注意力慢且易溢出的病根，是片外显存反复读写百 GB 级中间方阵**。H100 片上 SRAM 聚合带宽估算约 `33 TB/s`，片外 HBM3 却仅 `3.35 TB/s`。在 `64K` 序列下，案例模型全局层单张打分方阵重达 `206.2 GB`，未算完首层便超出 `80 GiB` 显存上限[[1]](https://arxiv.org/abs/2205.14135)[[2]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- **预填期靠片上分块与在线重缩放算出精确解，与线性层分块内核底层同构**。FlashAttention 维护三统计量流式扫过键值块，全程零方阵落盘；反向仅存 4 字节对数分母片上重算，多花约 `28%` 算力却提速 3 倍。案例模型与 DeepSeek / Kimi 预填期同样弃用串行循环，靠 `C=64` 分块矩阵乘配块间递推吃满张量核[[4]](https://arxiv.org/abs/1805.02867)[[5]](https://arxiv.org/abs/2407.08608)[[6]](https://arxiv.org/abs/2412.06464)[[7]](https://arxiv.org/abs/2510.26692)。
- **小批长文解码因少键值头导致流处理器空转，须靠 Flash-Decoding 沿序列轴唤醒**。单步解码查询长度为 1，查询维并行归零；案例模型全局层仅 `4` 个 KV 头，`B=4` 时全卡只派 `16` 个线程块，132 个 SM 中有 `116` 个闲置。沿历史轴切 `16` 片做结合律归约，可把带宽利用率从 `19%` 拉升至 `88%` 以上[[8]](https://arxiv.org/abs/2307.08691)[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[10]](https://arxiv.org/abs/2501.01005)。
- **生产内核靠 CSR 页表原位读页，并借 FlashMLA 矩阵吸收把算术强度提高四十倍**。FlashInfer 用 Gather-GEMM 免除离散页拼接；面对潜缓存架构，`FlashMLA` 让 128 个吸收查询头共享直读 `576` 维潜向量，解码算术强度从普通 GQA 的 `6～8` 跃至 `241.8 FLOPs/B`[[11]](https://arxiv.org/abs/2309.06180)[[12]](https://arxiv.org/abs/2405.04434)[[13]](https://github.com/deepseek-ai/FlashMLA)[[14]](https://arxiv.org/abs/2607.24653)。
- **超长上下文依赖稀疏挑取配异构双核流水，算子压榨后唯一底线是元素位宽**。部分架构靠 DSA 闪电索引仅取 `Top-2048` 条潜向量省掉 `98%` 搬运，案例模型与前沿架构用定长态原地覆写核配全局分页核。当每个必需元素只搬一次后，继续提速只能压缩单元素字节宽度[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[15]](https://arxiv.org/abs/2412.19437)[[16]](https://arxiv.org/abs/2606.19348)[[17]](https://github.com/fla-org/flash-linear-attention)。

![注意力提速三到十倍主线：顺应十倍带宽鸿沟把中间态锁死片上](assets/20-flash-attention/fig-01.svg)

上图总览本篇五章的闯关路线：H100 片上 SRAM 聚合带宽估算约 `33 TB/s` 而片外 HBM3 仅 `3.35 TB/s`，`64K` 序列下单张打分方阵达 `206 GB` 量级，远超 `80 GiB` 显存。

**与系列其他文档的分工**：算术强度与在线 Softmax 递推见 [ZTL-05｜数学｜优化、归一化与数值稳定](./05-optim-norm.md) 与 [ZTL-06｜数学｜一张纸算清算力、显存与缩放](./06-compute-memory-scaling.md)，现代注意力矩阵、旋转位置编码与分页调度见 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md)、[ZTL-09｜模型｜让模型知道顺序](./09-position.md) 与 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md)。本篇专攻注意力与线性状态算子的芯片级 I/O 机制；低比特量化与无损投机解码移交 [ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md) 与 [ZTL-22｜系统｜让草稿减少解码开销](./22-speculative.md)，万亿专家并行与长窗集群留给第 24 篇。

## 第 1 章 · 十倍带宽鸿沟与朴素注意力的显存崩溃

朴素注意力在长文本上必然溢出，根源是显存搬运瓶颈。在上一篇 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md) 中，分页块表与分块预填消除了跨请求的显存碎片与队头阻塞；然而进入单个算子内部，新的异常立刻出现：在单张 `80 GiB H100` 上装入 `Qwen3.8-27B`（BF16 权重约 `54 GB`，余下逾 `31 GB` 空间），送入单条 `64K`（`N=65,536`）长合同做预填，一旦回退到未融合的朴素注意力路径，显卡连第 1 层都跑不完就会抛出 OOM 报错[[1]](https://arxiv.org/abs/2205.14135)[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。下面顺着芯片物理存储金字塔，把单层注意力的读写字节与浮点乘加放在同一标尺下对账。

### 1.1 存储金字塔：SRAM 与 HBM 的十倍带宽落差

现代 GPU 遵循严格的金字塔存储层级，离张量核心越近，带宽越高、容量越小[[18]](https://resources.nvidia.com/en-us-ai-data-science/hopper-architecture-whitepaper)。以 NVIDIA H100 SXM5 为例，全卡集成 `132` 个流处理器（SM），第四代 Tensor Core 的 BF16 稠密峰值算力达 `989 TFLOPS`[[2]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)：

- **片上寄存器与共享内存（SRAM）**。每个 SM 配 `256 KB` 寄存器文件，共享内存最高可配 `228 KB/SM`，全卡 132 个 SM 合计仅约 `30.1 MB`。按每 SM 每时钟 128 B、1.98 GHz 估算，片上聚合带宽约 `30～33 TB/s`，几个时钟周期即可把数据块送进 Tensor Core[[1]](https://arxiv.org/abs/2205.14135)[[18]](https://resources.nvidia.com/en-us-ai-data-science/hopper-architecture-whitepaper)。
- **片上共享二级缓存（L2 Cache）**。全卡共享一块 `50 MB` 二级缓存，聚合带宽约 `12.0 TB/s`[[18]](https://resources.nvidia.com/en-us-ai-data-science/hopper-architecture-whitepaper)。
- **片外高带宽显存（HBM3）**。封装在计算裸片四周，容量 `80 GiB`（十进制约 `85.9 GB`），但全卡单向带宽仅 `3.35 TB/s`，比片上 SRAM 慢十倍[[2]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。

套用屋顶线模型，H100 的 BF16 算力带宽脊点为 `295.2 FLOPs/Byte`[[2]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)[[19]](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf)。任何算子只要每搬运 1 字节所做的有效乘加不足 295 次，计算阵列就大半空等总线喂数；谁能把中间数据留在 `33 TB/s` 的片上 SRAM 里复用，就能赢回近十倍有效带宽。

### 1.2 64K 显存清账：中间方阵如何撑满 80 GiB

追踪未开启片上融合的朴素 PyTorch 注意力链路[[1]](https://arxiv.org/abs/2205.14135)[[20]](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)：在即时执行模式下，每个独立算子各启动一个 CUDA 内核，必须从 HBM 读入完整输入并把完整输出写回 HBM。取 `Qwen3.8-27B` 单个全局 Gated GQA 层（`B=1, H_q=24, H_kv=4, d=256, N=65,536`，BF16 每元素 `2 B`）[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)，清点四步账单：

```math
S = \frac{QK^\top}{\sqrt{d}}, \quad S_{\mathrm{mask}} = \mathrm{mask}(S), \quad P = \mathrm{softmax}(S_{\mathrm{mask}}), \quad O = PV
```

真正必需的四张进出张量（`Q, O` 各 `0.805 GB`，6:1 共享后的 `K, V` 各 `0.134 GB`）合计不过 `1.88 GB`。真正撑爆显存的是平方膨胀的 $`N \times N`$ 中间方阵：单张 `(24, 65536, 65536)` 的 BF16 方阵重达 `206.16 GB`（二进制 `192.0 GiB`；换成 `Qwen3-32B` 的 64 个查询头更高达 `549.76 GB`[[21]](https://arxiv.org/abs/2505.09388)），首层申请 `S` 就直接超出 H100 的 `80 GiB` 物理上限。即便拆小头维度躲过崩溃，四步算子的 HBM3 读写流量依然庞大：

1. **打分矩阵乘**：读 `Q, K`（`0.94 GB`）、写出巨阵 `S`，产生 `207.10 GB` 流量。
2. **因果掩码填充**：读出 `S`、置右上三角为负无穷后写回 `S_mask`，往返 `412.32 GB`。
3. **行向 Softmax 归一**：读出 `S_mask`、写出概率巨阵 `P`，再次往返 `412.32 GB`。
4. **值向量加权聚合**：读入 `P`（`206.16 GB`）与 `V`（`0.13 GB`）并写出 `O`，产生 `207.10 GB`。

四步累加产生 `1,238.8 GB` 搬运流量（即便把掩码融进 Softmax 仍需 `826.5 GB`）[[1]](https://arxiv.org/abs/2205.14135)。反观有效计算量：计入因果折半后仅 `52.78 TFLOPs`，H100 纯计算只需 `53.4 ms`，按 `3.35 TB/s` 搬运数据却要等待 `246.7～369.8 ms`，时间全耗在显存总线上。

![片上 SRAM 比 HBM3 快十倍，朴素注意力却把百 GB 方阵反复写回显存](assets/20-flash-attention/fig-02.svg)

上方画板呈现了三级存储的十倍带宽落差。对照下方表格的片上分块流量 `24.5 GB`：当查询块取 `64` 行且同组 6 个查询头打包常驻 SRAM 时，外循环走 `1,024` 轮，因果掩码跳过右上角一半未来块后每个键值头组平均扫 `512.5` 轮，整层读取键值 `22.93 GB` 加 `Q, O` 各一趟 `1.61 GB`，合计仅 `24.54 GB`，较朴素路径缩减逾三十倍，算术强度一举跨过 `295.2 FLOPs/B` 脊点。

> **工程陷阱：以为开启常规图编译自动融合就能解决长序列注意力显存溢出**。常规逐元素融合器无法跨越整行求极值与求和的屏障，不能把前后两次大矩阵乘合并进同一个片上循环；只要标准 Softmax 要求看全整行才能除分母，百 GB 方阵就必须落盘 HBM，`64K` 预填仍在首层报 OOM。必须改用在线重缩放片上分块内核（FlashAttention），让中间方阵全程零字节落盘[[1]](https://arxiv.org/abs/2205.14135)[[22]](https://arxiv.org/abs/2112.05682)。

| 核心账本维度 | 朴素注意力（逐算子写回 HBM） | FlashAttention（片上 SRAM 分块） | 案例模型全局层对比 |
|---|---|---|---|
| 有效浮点乘加量 | 全方阵 $`4 H_q N^2 d`$ （未来区白算） | 因果跳过右上角，仅约 $`2 H_q N^2 d`$ | `105.6 TFLOPs` 降至 `52.8 TFLOPs` |
| HBM 读写复杂度 | $`\Theta(H_q N d + H_q N^2)`$ 平方级 | $`\Theta(H_q N^2 d^2 / M)`$ 受 SRAM 容量 $`M`$ 压制 | `826.5～1238.8 GB` 压至 `24.5 GB`（GQA 组打包） |
| 峰值激活显存 | $`\mathcal{O}(H_q N^2)`$ 须存巨阵 `S, P` | $`\mathcal{O}(H_q N d)`$ 仅存输出 `O` 与标量 `L` | 单表 `206.2 GB`（OOM）压至 `0.81 GB + 6.3 MB` |
| 屋顶线受限区间 | 受制于显存带宽墙（Memory-bound） | 重回张量核计算受限区（Compute-bound） | 算术强度从 `85～128` 跃升至 `>2,100 FLOPs/B` |

要把查询块留在仅 `228 KB` 的片上 SRAM 里流式扫过键值块直接算出输出，最大的障碍是跨整行耦合的 Softmax 分母。下一章推导如何在不看全后半行的前提下边扫描边无损修正结果。

## 第 2 章 · 在线 Softmax 与分块递推

单 SM 共享内存上限仅 `228 KB`，装入案例模型头宽 `d=256` 的张量时，片上每次最多常驻一块 `64` 行查询块（`32 KB`），余下空间配双缓冲轮流拉取 `64` 列键值块（4 块合占 `128 KB`），总计 `160 KB` 留出寄存器余量[[5]](https://arxiv.org/abs/2407.08608)[[8]](https://arxiv.org/abs/2307.08691)。片上同一时刻只见 64 列打分，却要算出关联整行 `65,536` 列的精确 Softmax，关键正是 [ZTL-05｜数学｜优化、归一化与数值稳定](./05-optim-norm.md) 的**在线 Softmax 指数重缩放递推**[[1]](https://arxiv.org/abs/2205.14135)[[4]](https://arxiv.org/abs/1805.02867)。

### 2.1 三统计量递推与零近似验证

采用 FlashAttention-2 的外层查询循环：第 `i` 个线程块把查询块常驻片上，内层循环将键值块流式搬入 SRAM 算完即弃，线程块内 4 个 Warp 各自切分不同查询子行并共享键值块，免除跨 Warp 同步[[8]](https://arxiv.org/abs/2307.08691)。每行查询在寄存器中只维护三个 FP32 滚动统计量（行最大值、指数分母和、未归一化输出向量），按三条递推式原位更新[[1]](https://arxiv.org/abs/2205.14135)[[8]](https://arxiv.org/abs/2307.08691)：

```math
m^{(j)} = \max(m^{(j-1)}, \tilde{m}^{(j)}), \quad \ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + e^{\tilde{m}^{(j)} - m^{(j)}} \tilde{\ell}^{(j)}
```

```math
\tilde{O}^{(j)} = \mathrm{diag}(e^{m^{(j-1)} - m^{(j)}}) \tilde{O}^{(j-1)} + e^{S^{(j)} - m^{(j)}} V^{(j)}
```

局部流式更新在实数域上与全局公式**零误差恒等**：后半行新块一旦出现更大峰值，重缩放因子便把旧分母和与旧输出折算到新基准，全程指数幂次恒不大于零，避免半精度上溢；扫完末块做一次除法写回 HBM，`206.2 GB` 中间方阵全程零落盘。

四元素手算核验：设单行打分 `s = [1, 3, 2, 4]`、标量值 `v = [10, 20, 30, 40]`，按块宽 `2` 分两拍流入：

- **第 1 拍流入前两项**：块极值 $`m^{(1)} = 3`$ ，相对指数 $`[e^{-2}, 1]`$ ，算得分母 $`\ell^{(1)} \approx 1.1353`$ 、累加器 $`\tilde{O}^{(1)} \approx 21.3534`$ 。
- **第 2 拍流入后两项**：全局极值更新为 $`m^{(2)} = 4`$ ，旧账乘折算因子 $`e^{-1}`$ ，得新分母 $`\ell^{(2)} \approx 1.5530`$ 、新累加器 $`\tilde{O}^{(2)} \approx 51.9167`$ 。
- **收尾除法核验**：$`O = 51.9167 / 1.5530 = 33.430`$ ，与看全四列的标准真值完全一致。

### 2.2 因果跳过与反向重算规律

主循环放进 SRAM 带来三项硬件收益[[1]](https://arxiv.org/abs/2205.14135)[[5]](https://arxiv.org/abs/2407.08608)：其一，**因果右上角整块跳过**，直接省下近 `50%` 算力与带宽；其二，H100 专属的 **FlashAttention-3 异步乒乓重叠**[[5]](https://arxiv.org/abs/2407.08608)[[18]](https://resources.nvidia.com/en-us-ai-data-science/hopper-architecture-whitepaper)，生产者 Warp 驱动 TMA 异步预取键值、消费者 Warp 错峰交叠求指数与矩阵乘，将 BF16 实测算力推至 `740～840 TFLOPS`；其三，训练期的**反向传播重算提速**[[1]](https://arxiv.org/abs/2205.14135)[[22]](https://arxiv.org/abs/2112.05682)——前向每头每词只存 `4 字节` FP32 对数分母 $`L_i = m_i + \ln \ell_i`$ （64K 单层 24 头仅 `6.29 MB`），反向拉回 SRAM 当场重算局部概率块求导，浮点量增加约 `25%～28%`，却省掉数百 GB 显存往返，反向反而快约 `3` 倍。

### 2.3 线性架构预填为何也走分块

理解了 SRAM 分块规律，就能看懂混合架构的内核设计。案例模型（48 层 GDN）与线性混合架构（69 层 KDA）虽为线性复杂度递推，但预填长提示词时逐词串行属于矩阵乘向量，喂不饱要求 `64×64` 方块的 Tensor Core，算力利用率不足一成[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[6]](https://arxiv.org/abs/2412.06464)[[7]](https://arxiv.org/abs/2510.26692)[[17]](https://github.com/fla-org/flash-linear-attention)。生产内核（`Chunkwise GDN / FlashKDA`）将长序列切成 `C=64` 分块放进 SRAM，块内借 WY 紧凑表示打包成稠密矩阵乘吃满张量核，块间让 `128×128` 定长状态阵跨块传递，串行步数缩减 64 倍且零方阵落盘。

![片上 SRAM 分块锁死中间态：FA 在线重缩放与 GDN 分块递推完全同构](assets/20-flash-attention/fig-03.svg)

对照上方画板的片上数据流：外层查询块与滚动三元组始终锚定在高速寄存器与 SRAM 内，内层键值块扫过芯片并当场释放。

> **工程陷阱：手写稠密浮点 4D 掩码张量传入接口，触发静默回退慢路径**。构造 `(B, 1, N, N)` 浮点 `attn_mask` 传入 `scaled_dot_product_attention` 本身已占平方级显存，还会迫使调度器退回未融合后端，导致前向变慢五倍并在 `32K` 处溢出。应统一传 `is_causal=True` 或变长偏移 `cu_seqlens`，并用 `sdpa_kernel` 锁定融合后端[[8]](https://arxiv.org/abs/2307.08691)[[20]](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。

*35 行自包含分块因果 FlashAttention：验证在线三统计量递推零误差（max_diff < 1e-6）与因果整块跳过*

```python
import math, numpy as np

np.random.seed(42)
N, d, Br, Bc = 256, 128, 32, 32
Q = np.random.randn(N, d).astype(np.float32)
K = np.random.randn(N, d).astype(np.float32)
V = np.random.randn(N, d).astype(np.float32)
scale = 1.0 / math.sqrt(d)

def standard_causal_attn(Q, K, V):
    S = np.einsum("id,jd->ij", Q, K) * scale
    S = np.where(np.triu(np.ones((N, N), dtype=bool), k=1), -np.inf, S)
    P = np.exp(S - np.max(S, axis=-1, keepdims=True))
    return np.einsum("ij,jd->id", P / np.sum(P, axis=-1, keepdims=True), V)

def flash_causal_attn(Q, K, V, Br=32, Bc=32):
    O, L = np.zeros_like(Q), np.zeros((N, 1), dtype=np.float32)
    skipped, total = 0, (N // Br) * (N // Bc)
    for r0 in range(0, N, Br):
        Qi = Q[r0:r0 + Br]
        m_i = np.full((Br, 1), -np.inf, dtype=np.float32)
        l_i, O_tilde = np.zeros((Br, 1), dtype=np.float32), np.zeros((Br, d), dtype=np.float32)
        for c0 in range(0, N, Bc):
            if c0 > r0 + Br - 1:  # 右上角纯未来分块整块跳过，零 HBM 读取零乘加
                skipped += 1; continue
            Kj, Vj = K[c0:c0 + Bc], V[c0:c0 + Bc]
            Sij = np.einsum("id,jd->ij", Qi, Kj) * scale
            if c0 + Bc - 1 > r0:  # 仅主对角线穿过的分块执行逐元素因果屏蔽
                Sij = np.where(np.arange(c0, c0 + Bc)[None, :] > np.arange(r0, r0 + Br)[:, None], -np.inf, Sij)
            m_new = np.maximum(m_i, np.max(Sij, axis=-1, keepdims=True))
            alpha, P_tilde = np.exp(m_i - m_new), np.exp(Sij - m_new)
            l_i = alpha * l_i + np.sum(P_tilde, axis=-1, keepdims=True)
            O_tilde = alpha * O_tilde + np.einsum("ij,jd->id", P_tilde, Vj)
            m_i = m_new
        O[r0:r0 + Br], L[r0:r0 + Br] = O_tilde / l_i, m_i + np.log(l_i)
    return O, L, skipped, total

O_ref = standard_causal_attn(Q, K, V)
O_fa, L_fa, sk, tot = flash_causal_attn(Q, K, V, Br, Bc)
print(f"三统计量递推与因果块跳过验证")
print(f"max_diff={np.max(np.abs(O_ref - O_fa)):.2e}")
print(f"因果块跳过率：{sk}/{tot} ({sk/tot:.1%})")
```

*输出*

```text
三统计量递推与因果块跳过验证
max_diff=3.58e-07
因果块跳过率：28/64 (43.8%)
```

逐段拆解上述分块内核：内循环首行 `if c0 > r0 + Br - 1` 识别纯未来右上角分块，命中时直接跳过；仅主对角线穿过的边界块做逐元素屏蔽，随后借重缩放因子 `alpha = np.exp(m_i - m_new)` 将旧分母 `l_i` 与累加器 `O_tilde` 折算到新极值基准。循环结束时同步写出精确输出 `O` 与 4 字节对数分母 `L = m_i + np.log(l_i)` 供反向重算复用；实测分块结果与全方阵基准最大偏差仅 `3.58e-07`，64 个分块跳过 28 块（`43.8%`），随序列加长跳过率渐近 `50.0%`。

预填期的百 GB 级中间方阵已经消除，但转入单行查询的长文逐词解码阶段后，小批少键值头模型（如案例模型全局层仅 4 个键值头、4 路 `128K` 并发）上全卡 132 个 SM 会有 116 个陷入闲置，HBM3 带宽利用率跌破两成。下一章排查并解决解码期的网格饥饿。

## 第 3 章 · Split-K 沿序列轴唤醒

考察在双卡流水（`PP=2`，单卡保留全部键值头）或单卡 FP8 权重配 BF16 缓存的 H100 上，以 `B=4` 并发服务案例模型运行 `128K`（`131,072` 词）长文精读问答[[2]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

4 路请求在 16 个全局 GQA 层的 BF16 历史缓存合占 `34.36 GB`，按 H100 单向带宽 `3.35 TB/s` 核算物理极限仅需 `10.26 ms`。但沿用预填期的标准网格切分时只有少数 SM 在工作：按本节建模示意参数（未切分有效带宽 `0.62 TB/s`、利用率 `18.5%`），16 层注意力解码耗时高达 `55.4 ms`[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。

### 3.1 小批少头的网格饥饿问题

FlashAttention-2 沿着批大小 `B`、键值头组 `H_kv` 与查询分块数 `T_r` 三个维度派发线程块，预填期单条 `64K` 请求仅查询维就能切出 `1,024` 个块铺满全卡。迈入逐词解码阶段后，查询长度退化为单行 `L_q = 1`，查询分块数缩成 `1`[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)；同时案例模型全局层每层仅设 `H_kv = 4` 个键值头（同组 6 个查询头打包进同一线程块的 SRAM）[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.01005)。

在 `B=4` 并发下，全卡启动的线程块仅 `4 × 4 × 1 = 16` 个：整张 `132` SM 的 H100 上有 `116` 个 SM（`87.9%`）全程空转。HBM3 控制器必须靠上百个 SM 并发挂起深队列读请求才能掩盖寻址延迟，仅靠 16 个 SM 自然抽不满带宽[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[18]](https://resources.nvidia.com/en-us-ai-data-science/hopper-architecture-whitepaper)。

### 3.2 结合律归约与带宽提升

唯一足够长的剩余维度是历史键值序列维 `L_kv = 131,072`。**Flash-Decoding**（键值轴 Split-K 并行）将每条请求的 `128K` 历史缓存沿序列轴均分成多个不相交分片，派发多倍线程块并行扫描[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[10]](https://arxiv.org/abs/2501.01005)。第 2 章的在线三统计量天然满足**结合律**：各分片算出局部极值、局部指数和与局部未归一化输出写入微小暂存区，再启动轻量归约内核对全部 $`S_k`$ 片做一次精确合并[[4]](https://arxiv.org/abs/1805.02867)[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[10]](https://arxiv.org/abs/2501.01005)：

```math
m_{\mathrm{glob}} = \max_{s} m^{(s)}, \quad \ell_{\mathrm{glob}} = \sum_{s=1}^{S_k} e^{m^{(s)} - m_{\mathrm{glob}}} \ell^{(s)}, \quad O_{\mathrm{final}} = \ell_{\mathrm{glob}}^{-1} \sum_{s=1}^{S_k} e^{m^{(s)} - m_{\mathrm{glob}}} \tilde{O}^{(s)}
```

回到案例模型对账：取分片数 `S_k = 16`（每片扫 `8,192` 词），活跃线程块从 `16` 扩增至 `256` 个，分两波铺满全部 `132` 个 SM。全卡 FP32 归约暂存区总体积仅 $`4 \times 24 \times 16 \times 258 \times 4 \approx 1.58\;\text{MB}`$ ，在 `50 MB` 片上 L2 缓存内归约耗时不足 `0.05 ms`。按同一组带宽建模参数，有效带宽从 `0.62 TB/s` 升至 `2.96 TB/s`（利用率 `88.4%`），16 层注意力解码耗时从 `55.4 ms` 降至 `11.65 ms`（零损提速 `4.75` 倍）[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[10]](https://arxiv.org/abs/2501.01005)。

![Split-K 沿历史序列切 16 片，唤醒 Qwen3.8 解码期空转的 116 个 SM](assets/20-flash-attention/fig-04.svg)

上方画板对比了唤醒前后的流处理器占用率：上半幅未切分仅 16 条泳道忙碌，下半幅 16 等分后 256 个线程块铺满 132 个 SM。在 `DeepSeek-V3` 或线性混合架构的全局 MLA 层中整层只共享 `1` 个潜键值头，`B=4` 时未切分仅 `4` 个线程块，更必须靠序列轴动态切分铺满全卡。

> **工程陷阱：忽略序列长短与并发高低，静态硬编码过大的 `Split-K` 分片数（如固定 64）**。在短对话（`512` 词）或高并发（`B=128`）下，`B=128` 自带 `512` 个线程块已铺满 132 个 SM，再切 64 片会让每片仅剩 8 个词，暂存写回与归约同步开销反而让单步解码变慢三成。应交由 FlashInfer 调度器动态裁定，仅当 `B × H_kv` 小于两倍 SM 数且单分片不短于 `256` 词时按需切分[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[10]](https://arxiv.org/abs/2501.01005)。

*案例模型 全局层（24Q/4KV×256）Split-K=16 局部三元组结合律归约零误差验证（16 → 256 线程块）*

```python
import math, numpy as np

np.random.seed(2026)
B, Hq, Hkv, Lkv, dh, Sk = 4, 24, 4, 4096, 256, 16                  # 对齐 案例模型 6:1 GQA 形状
q_dec = np.random.randn(B, Hkv, Hq // Hkv, dh).astype(np.float32)  # 同组 6 个 Q 头打包进单块共享 KV
k_cache = np.random.randn(B, Hkv, Lkv, dh).astype(np.float32)
v_cache = np.random.randn(B, Hkv, Lkv, dh).astype(np.float32)
sc = 1.0 / math.sqrt(dh)

# 1. 无 Split-K 基准：全卡仅 B*Hkv = 16 个线程块串行扫完整条历史（H100 上 116 个 SM 空转）
logits = np.einsum("bhgd,bhkd->bhgk", q_dec, k_cache) * sc
p_ref = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
o_ref = np.einsum("bhgk,bhkd->bhgd", p_ref / np.sum(p_ref, axis=-1, keepdims=True), v_cache)

# 2. Split-K=16 路径：沿历史轴切成 256 个线程块独立产出局部三元组 (m_s, l_s, O_tilde_s)
chunk = Lkv // Sk
m_list, l_list, ot_list = [], [], []
for s in range(Sk):
    ks, vs = k_cache[:, :, s * chunk:(s + 1) * chunk], v_cache[:, :, s * chunk:(s + 1) * chunk]
    sc_s = np.einsum("bhgd,bhkd->bhgk", q_dec, ks) * sc
    m_s = np.max(sc_s, axis=-1, keepdims=True)
    p_s = np.exp(sc_s - m_s)
    m_list.append(m_s)
    l_list.append(np.sum(p_s, axis=-1, keepdims=True))
    ot_list.append(np.einsum("bhgk,bhkd->bhgd", p_s, vs))

# 3. 轻量对数级合并归约：利用在线三元组结合律一步还原精确全局输出
M_st, L_st, OT_st = np.stack(m_list, axis=0), np.stack(l_list, axis=0), np.stack(ot_list, axis=0)
m_glob = np.max(M_st, axis=0, keepdims=True)
rescale = np.exp(M_st - m_glob)
o_splitk = np.sum(rescale * OT_st, axis=0) / np.sum(rescale * L_st, axis=0)
print(f"Split-K 沿历史轴切分唤醒 SM")
print(f"活跃线程块：{B*Hkv} -> {B*Hkv*Sk}")
print(f"三元组合并最大误差：{np.max(np.abs(o_ref - o_splitk)):.2e}")
```

*输出*

```text
Split-K 沿历史轴切分唤醒 SM
活跃线程块：16 -> 256
三元组合并最大误差：2.35e-07
```

逐段拆解 `Split-K=16` 归约脚本：首段将单步查询重排为 `(B, Hkv, 6, dh)`，把同组 6 个查询头打包进同一线程块共享键值读取；分片循环把历史轴切成 16 段并行算出局部三元组；合并核跨 16 片求全局极值 `m_glob`，乘重缩放因子 `np.exp(M_st - m_glob)` 做加权除法。实测活跃线程块从 `16` 扩至 `256`，与整扫基准的最大误差仅 `2.35e-07`。

生产引擎里的分页块是离散存储的，同时面对 `DeepSeek-V3/V4` 与线性混合架构的潜空间缓存，解码期不能把潜向量直接解压回显存或片上。下一章拆解 CSR 页表直读与 `FlashMLA` 矩阵吸收。

## 第 4 章 · FlashMLA 吸收与稀疏挑取

把内核放进真实推理引擎（vLLM V1 与 SGLang）时，算子必须同时应对两类结构变化：分页管理把连续缓存拆成了离散物理页，而前沿模型转向潜空间压缩、稀疏挑取与线性混合架构[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.01005)[[11]](https://arxiv.org/abs/2309.06180)[[14]](https://arxiv.org/abs/2607.24653)[[15]](https://arxiv.org/abs/2412.19437)[[16]](https://arxiv.org/abs/2606.19348)。

### 4.1 FlashInfer CSR 页表原位直读：Gather-GEMM 免除离散页拼接

若注意力内核只接受连续显存，引擎每步前向都得先拼接离散物理页，刚省下的带宽会被拷贝抵消。**FlashInfer** 与 **FlashMLA** 直接把压缩行稀疏（CSR）页表写进内核接口[[10]](https://arxiv.org/abs/2501.01005)[[13]](https://github.com/deepseek-ai/FlashMLA)：

- **三级紧凑页表寻址**。内核接收全局页池、请求页偏移、物理页号与尾页有效词数，长短不一的请求可零填充同批运行[[10]](https://arxiv.org/abs/2501.01005)。
- **片上 Gather-GEMM 异步融合**。生产者 Warp 查表换算物理页基址，驱动 TMA 一步把离散页拉入连续 SRAM 缓冲直喂 Tensor Core[[10]](https://arxiv.org/abs/2501.01005)[[13]](https://github.com/deepseek-ai/FlashMLA)，全程零拷贝且公共前缀页在 `50 MB` L2 缓存中高频命中。

### 4.2 矩阵吸收与算术强度

回顾 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md) 规格：`DeepSeek-V3` 每层含 `128` 个查询头（内容维 `128` 加旋转维 `64`，值维 `128`），HBM 每层每词只存一条 `512` 维潜向量加一条共享 `64` 维旋转键，BF16 下仅占 `1,152 B/词`[[15]](https://arxiv.org/abs/2412.19437)。若解压成 128 头完整键值写回 HBM，每词涨至 `81,920 B`（膨胀 `71.1` 倍）；若尝试在片上 SRAM 动态解压，单层 128 头的两张上投影权重本身就重达 `33.55 MB`，是单 SM `228 KB` 共享内存的 `147` 倍，根本放不下。

关键设计是 **`FlashMLA` 的权重矩阵吸收**（Weight Absorption）[[12]](https://arxiv.org/abs/2405.04434)[[13]](https://github.com/deepseek-ai/FlashMLA)：因 `64` 维旋转键已提前解耦，内容通道不再夹杂位置旋转矩阵，借乘法结合律在解码前先把单步查询左乘转置矩阵吸成 `512` 维潜查询，把值上投影推迟到历史加权求和之后：

```math
(q_h^C)^\top (W_h^{UK} c_j^{KV}) = \tilde{q}_h^\top c_j^{KV}, \quad o_h = W_h^{UV} \sum_{j=1}^{L_{kv}} P_{h,j} c_j^{KV}
```

全部 `128` 个吸收查询头叠成一张 `(128, 576)` 稠密矩阵（BF16 下仅 `144 KB` 常驻片上），共同对同一份潜缓存块做矩阵乘。每从 HBM 读入 1 词（`1,152 B`），128 个头同步执行 `278,528 FLOPs`，解码算术强度从普通 6:1 GQA 的 `6.0 FLOPs/B` 跃升四十倍至 `241.78 FLOPs/Byte`；开启 FP8 潜缓存后达 `483.6 FLOPs/B`，直接跨过 H100 脊点。FlashMLA 官方仓库报告其在 H800 SXM5 算力受限配置下可达 `660 TFLOPS`[[13]](https://github.com/deepseek-ai/FlashMLA)。

> **工程陷阱：把解码期高效的 MLA 矩阵吸收路径直接照搬到长文本 Prefill 阶段**。预填本就处于算力受限区，吸收路径把单头点积与聚合宽度扩大了三倍多，会使平方级矩阵乘算力增加 `3.4` 倍，导致 `64K` 预填首词延迟慢两倍多。必须分阶段切换：Prefill 走显式升维配窄头宽 `FA-3` 省算力，Decode 切回吸收态 `FlashMLA` 省带宽[[12]](https://arxiv.org/abs/2405.04434)[[13]](https://github.com/deepseek-ai/FlashMLA)。

### 4.3 稀疏挑取与混合双核流水：DSA Top-2048 及 GDN/KDA 原地覆写

进入 `128K～1M` 超长窗口后，前沿架构在算子层补齐了两项设计[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[14]](https://arxiv.org/abs/2607.24653)[[15]](https://arxiv.org/abs/2412.19437)[[16]](https://arxiv.org/abs/2606.19348)：

- **稀疏索引 Gather 内核（`DeepSeek-V3.2 DSA` 与 `V4 CSA`）**。先运行轻量 FP8 闪电索引核粗扫全长，挑出 `Top-2048` 个高分词下标，稀疏版 `FlashMLA` 按下标从页池精准读取这 2,048 条潜向量，在 `128K` 长度下省掉 `98.4%` 的 KV 搬运与计算，同时全量主潜缓存仍保留备查[[13]](https://github.com/deepseek-ai/FlashMLA)[[15]](https://arxiv.org/abs/2412.19437)。
- **混合架构异构双核流水（案例模型与 `Kimi K3`）**。在案例模型单步解码中，48 层 GDN 切至融合状态原地覆写核，每步只读写固定 `128×128` 状态阵，耗时与序列长度脱钩，余下 16 层全局锚点交由 `Split-K` 分页 GQA 精确检索[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[17]](https://github.com/fla-org/flash-linear-attention)；`Kimi K3` 同理用 69 层 `FlashKDA` 配 24 层 `FlashMLA`，实现 `1M` 上下文解码 `6.3` 倍提速[[7]](https://arxiv.org/abs/2510.26692)[[14]](https://arxiv.org/abs/2607.24653)。

![FlashMLA 矩阵吸收将算术强度拉升四十倍，逼近 H100 算力带宽双饱和](assets/20-flash-attention/fig-05.svg)

上方画板汇总了现代引擎内的双路异构内核架构：左侧潜空间分支靠 128 头吸收矩阵配稀疏下标挑取同时吃满带宽与张量核，右侧线性混合分支将 `3:1` 交替层的状态原地覆写与分页全局检索编入同一流水线。

*FlashMLA 矩阵吸收恒等核验与算术强度对账：零误差免除 71 倍显存展开，解码强度从 6.0 跃至 241.8 FLOPs/B*

```python
import math, numpy as np

np.random.seed(2026)
Hq_mla, dc, d_nope, d_rope, dv, T = 128, 512, 128, 64, 128, 256
q_C, q_R = np.random.randn(Hq_mla, d_nope), np.random.randn(Hq_mla, d_rope)
c_KV, k_R = np.random.randn(T, dc), np.random.randn(T, d_rope)
W_UK = np.random.randn(Hq_mla, d_nope, dc) * 0.05
W_UV = np.random.randn(Hq_mla, dv, dc) * 0.05
sc_mla = 1.0 / math.sqrt(d_nope + d_rope)

# 1. 反例显式解压路径：展开 128 头完整键值（每词膨胀至 81,920 B，达潜缓存 1,152 B 的 71.1 倍！）
K_C, V_C = np.einsum("hdk,tk->htd", W_UK, c_KV), np.einsum("hvk,tk->htv", W_UV, c_KV)
lg_exp = (np.einsum("hd,htd->ht", q_C, K_C) + np.einsum("hr,tr->ht", q_R, k_R)) * sc_mla
p_e = np.exp(lg_exp - np.max(lg_exp, axis=-1, keepdims=True))
o_exp = np.einsum("ht,htv->hv", p_e / np.sum(p_e, axis=-1, keepdims=True), V_C)

# 2. FlashMLA 吸收路径：W_UK 左吸成 (128, 576) 稠密查询阵，128 头共享直读 576 维潜缓存跑矩阵乘
q_abs = np.concatenate([np.einsum("hdk,hd->hk", W_UK, q_C), q_R], axis=-1)
kv_lat = np.concatenate([c_KV, k_R], axis=-1)
lg_abs = np.einsum("hd,td->ht", q_abs, kv_lat) * sc_mla
p_a = np.exp(lg_abs - np.max(lg_abs, axis=-1, keepdims=True))
o_tilde = np.einsum("ht,tk->hk", p_a / np.sum(p_a, axis=-1, keepdims=True), c_KV)
o_abs = np.einsum("hvk,hk->hv", W_UV, o_tilde)

ai_qwen38_gqa = (2 * 6 * 256 + 2 * 6 * 256) / (2 * 256 * 2)          # Qwen3.8 6:1 GQA BF16
ai_flashmla   = (2 * 128 * 576 + 2 * 128 * 512) / (576 * 2)          # DeepSeek FlashMLA BF16
print(f"矩阵吸收零误差恒等验证与强度对账")
print(f"误差幅度：{np.max(np.abs(o_exp - o_abs)):.2e}")
print(f"算术强度：Qwen GQA={ai_qwen38_gqa:.1f} vs FlashMLA={ai_flashmla:.1f} FLOPs/B")
```

*输出*

```text
矩阵吸收零误差恒等验证与强度对账
误差幅度：2.05e-15
算术强度：Qwen GQA=6.0 vs FlashMLA=241.8 FLOPs/B
```

逐段拆解矩阵吸收实现：代码先用 `einsum("hdk,hd->hk", W_UK, q_C)` 将键上投影吸收进单步查询，拼上 `64` 维旋转查询构成 `(128, 576)` 稠密阵 `q_abs`，直接对 `512` 维潜向量 `c_KV` 求概率加权和 `o_tilde`，最后左乘一次 `W_UV` 还原 128 头输出。吸收路径与显式解压路径的最大误差仅 `2.05e-15`（双精度浮点舍入级零误差），算术强度从 `6.0` 跃至 `241.8 FLOPs/B`。阅读下表时重点比对第 3 列算术强度与第 4 列的阶段切换边界：

| 现代内核形态 | 代表架构落点 | 解码算术强度（BF16） | 核心 I/O 机制与阶段分工 |
|---|---|---|---|
| FA-3 分页因果核 | 全部全局注意力层 Prefill | 预填 `>1,500 FLOPs/B` | TMA 异步双缓冲 + 乒乓重叠，吃满张量核 80% 峰值 |
| FlashInfer Split-K | 案例模型（16 全局层）<br>`Qwen3-32B`（64 层） | `6.0～8.0 FLOPs/B`<br>（纯带宽受限） | CSR 页表原位 Gather + 动态切历史轴唤醒全部 SM |
| FlashMLA（含稀疏） | `DeepSeek-V3 / V3.2`<br>`Kimi K3`（24 全局层） | `241.8 FLOPs/B`<br>（FP8 达 `483.6`） | 128 头吸收共享 576 维潜缓存；配 DSA 省 98% 搬运 |
| Chunkwise / 递推核 | `Qwen3.8`（48 层 GDN）<br>`Kimi K3`（69 层 KDA） | 解码固定 $`\mathcal{O}(1)`$ 读写<br>（与长度脱钩） | 预填走 `C=64` 分块矩阵乘；解码原地覆写定长状态阵 |

CSR 页表直读、`FlashMLA` 矩阵吸收、DSA 稀疏挑取与 GDN/KDA 原地状态覆写把单步算子的冗余搬运清零后，总线上剩下的每个字节都是权重与缓存本体。下面汇总长文三阶段四笔账定案与验收清单。

## 第 5 章 · 注意力访存优化总账、核对清单与自测

围绕利用十倍片上带宽差把中间数据留在芯片内部的主线，本章汇总 H100 SXM5（`80 GiB`，`3.35 TB/s`）上三阶段演进的四笔账定案、8 项上线核对清单与 5 道定量自测题[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[5]](https://arxiv.org/abs/2407.08608)[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[13]](https://github.com/deepseek-ai/FlashMLA)。

### 五大核心指标与实战清单

下图与总表汇总了第 1 至第 4 章账目：容量与流量按公开配置实算，带宽利用率、MFU、耗时与吞吐为建模设定示意（非线上实测），评估对象涵盖案例模型（单路 `64K` 预填及双卡 `PP=2` 下 `B=4×128K` 解码）与 DSA 稀疏架构。跨机房网络抖动未计入，投产前须在目标集群运行 `ncu` 与 `vllm bench serve` 归档实测快照[[2]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)[[10]](https://arxiv.org/abs/2501.01005)[[15]](https://arxiv.org/abs/2412.19437)。

![三轮 I/O 革命把长文预填从 OOM 救活，并将解码带宽推至 88% 天花板](assets/20-flash-attention/fig-06.svg)

| 四笔账维度 | 阶段 0：朴素逐算子路径 | 阶段 1：FA-3 + Chunkwise 分块 | 阶段 2：叠 Split-K / FlashMLA 完全体 |
|---|---|---|---|
| 效果账 | 长文 `64K` 首层即 OOM 无法服务 | 在线重缩放精确等价，PPL 零损（`±0.00`） | Split-K 与 MLA 吸收零误差；DSA 微损 `<0.1%` |
| 显存账 | 单张 `S` 占 `206.2 GB`，远超 `80 GiB` | 方阵归零，单层激活压至 `0.81 GB + 6.3 MB` | 仅增 `1.58 MB` 归约暂存；CSR 原位读页零拼接 |
| 时延账 | 总线空等数百毫秒且崩溃中断 | 预填救活（MFU `74.5%`）；小批解码仅 `18.5%` 带宽（16 层耗时 `55.4 ms`） | 唤醒全部 132 SM，带宽达 `88.4%`，16 层解码压至 `11.65 ms`（TPOT `41.6 ms`） |
| 成本账 | 合规输出为零（全量超时废单） | 双卡输出仅 `44.8 tok/s`，大半算力空转耗费预算 | 合规吞吐翻倍至 `96.2 tok/s`（叠 FlashMLA/DSA 降本逾八成） |

> **上线核对清单：超长上下文注意力与混合状态内核上线必查 8 项**
>
> - **禁用稠密 4D 浮点掩码防静默退化**。统一传 `is_causal=True` 或 `cu_seqlens`，并用 `sdpa_kernel` 锁定融合后端[[8]](https://arxiv.org/abs/2307.08691)[[20]](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。
> - **大头宽匹配片上 SRAM 分块尺寸**。对案例模型的 `head_dim=256`，确认分块收窄至 `64×64`，守住单 SM `228 KB` 上限[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[5]](https://arxiv.org/abs/2407.08608)。
> - **片上滚动统计量强制 FP32 维护**。三统计量与对数分母 `LSE` 必须固定为 `FP32`，杜绝低精度累加截断[[1]](https://arxiv.org/abs/2205.14135)[[4]](https://arxiv.org/abs/1805.02867)。
> - **线性混合层预填必开 Chunkwise 内核**。确认案例模型（GDN）与线性架构（KDA）预填走 `C=64` 分块矩阵核，解码切回原地状态覆写核[[6]](https://arxiv.org/abs/2412.06464)[[7]](https://arxiv.org/abs/2510.26692)[[17]](https://github.com/fla-org/flash-linear-attention)。
> - **少 KV 头模型解码必查活跃线程块**。凡满足 `B × H_kv < 2 × SM 数` 且长度超 `2K`，确认动态 `Split-K` 已激活且带宽利用率超 `80%`[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)[[10]](https://arxiv.org/abs/2501.01005)。
> - **CSR 页表 Gather-GEMM 零拼接核验**。检查 GPU 时间线，确保注意力内核前后绝无 `cat / copy` 离散页的拷贝算子[[10]](https://arxiv.org/abs/2501.01005)[[11]](https://arxiv.org/abs/2309.06180)。
> - **MLA 严守预填与解码双路径切换**。Prefill 期走显式窄维投影配 `FA-3` 省算力，Decode 期切至 `FlashMLA` 矩阵吸收态省带宽[[12]](https://arxiv.org/abs/2405.04434)[[13]](https://github.com/deepseek-ai/FlashMLA)。
> - **DSA 稀疏核分清省搬运与留全量池**。启用 DSA 挑取 `Top-2048` 加速访存时，为 HBM 主潜缓存预留完整全长容量[[13]](https://github.com/deepseek-ai/FlashMLA)[[15]](https://arxiv.org/abs/2412.19437)。

### 自测题与下一站

**自测题 1（64K 朴素路径对比 FA-3 片上分块流量精算）**。考察单层案例模型全局注意力，设 `B=1, H_q=24, H_kv=4, d=256, N=65,536`，采用 BF16（`2 B`）。先求单张打分阵 `S` 的体积，再求采用 `B_r=64`、同组 6 个头打包且因果折半的 FA-3 总读写量。

**参考解析**：单张 `S` 重达 $`24 \times 65536^2 \times 2\;\text{B} = 206.16\;\text{GB}`$ （`192.0 GiB`），单表即超出 80 GiB H100。同组 6 个查询头打包后，每个键值头组平均扫 `512.5` 轮，整层读取键值共约 `22.93 GB`，加上 `Q, O` 各读写一次（`1.61 GB`），总流量仅 `24.54 GB` 且零方阵落盘。

**自测题 2（在线 Softmax 跨块重缩放手算）**。某查询行扫完第 1 块后状态为 $`m^{(1)}=2.0`$ 、$`\ell^{(1)}=3.0`$ 与 $`\tilde{O}^{(1)}=15.0`$ 。第 2 块流入打分 `[1.0, 4.0]` 与标量值 `[10.0, 50.0]`。手算更新后的三统计量与最终输出 $`O`$ （取 $`e^{-2}\approx 0.1353`$ ，$`e^{-3}\approx 0.0498`$ ）。

**参考解析**：全局极值更新为 $`m^{(2)} = 4.0`$ ，旧账缩放因子为 `0.1353`，新块指数为 `[0.0498, 1.0]`，更新后分母为 $`\ell^{(2)} \approx 1.4557`$ 、累加器为 $`\tilde{O}^{(2)} \approx 52.5275`$ ，最终输出 $`O \approx 36.08`$ 。

**自测题 3（案例模型解码空转 SM 核算与 Split-K 规划）**。在单张 `132` SM 的 H100 上以 `B=6` 并发解码案例模型（`H_kv=4`，同组查询头打包），未开 Split-K 时有多少个 SM 空转？若要求总线程块数至少达 SM 总数的 `2` 倍，最小整数分片数 $`S_k`$ 取多少？

**参考解析**：未开切分时活跃块数仅 `6 × 4 = 24` 个，全卡有 `132 - 24 = 108` 个 SM（`81.8%`）空转；由 $`24 \times S_k \ge 264`$ 解得最小整数 $`S_k = 11`$ ，工程对齐 2 的幂常取 `16`。

**自测题 4（228 KB 共享内存下的大头宽分块上限）**。对 `d=256` 的 BF16 内核，单 SM 共享内存（`228 KB`）需常驻 1 块 `Q_i`，双缓冲同时容纳 2 块 `K_j` 与 2 块 `V_j`。若取正方形分块 $`B_{\text{tile}}`$ 且为 2 的幂，$`B_{\text{tile}}`$ 最大取多少？

**参考解析**：5 张正方形 BF16 分块共占 $`2.5 \times B_{\text{tile}}\;\text{KB}`$ ，由 $`2.5 \times B_{\text{tile}} \le 228`$ 解得 $`B_{\text{tile}} \le 91.2`$ ，在 2 的幂次中最大取 $`B_{\text{tile}} = 64`$ （合计占 `160 KB`）。

**自测题 5（FlashMLA 显存读取缩减比与 FP8 脊点跨越）**。对 `DeepSeek-V3` 单步解码（`H_q=128`，`576` 维潜缓存），求显式展开 128 头键值（键 192 维、值 128 维）相对直读潜缓存的读取字节比；若潜缓存量化为 FP8（`1 B`），吸收态算术强度是多少？

**参考解析**：显式展开每词读 `81,920 B`，潜缓存每词读 `1,152 B`，读取缩减比达 `71.11 : 1`；换用 FP8 后每词仅读 `576 B`，乘加仍为 `278,528 FLOPs`，算术强度翻倍至 `483.56 FLOPs/Byte`。

算子层面的冗余往返读写已被片上 SRAM 清零，`Split-K` 与 `FlashMLA` 也把 HBM3 带宽利用率推到了 `88%` 以上。此刻流经总线的只剩下每个权重与缓存元素占 2 字节的位宽底线——BF16 下重达 `54 GB` 的案例模型权重依然放不进单张 `32 GiB RTX 5090` 或 `24 GiB RTX 4090`。要想把并发池与峰值吞吐再翻一倍，唯一的突破口是压缩数值表示本身：把每个数字从 16 比特压成 8 比特（FP8 / INT8）乃至 4 比特（FP4 / INT4）。下一篇 [ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md) 将算清精度与内存的交换账。

### 诚实清单：未核实与有时效的说法

1. DSA 闪电索引仅取 Top-2048 条潜向量省掉 `98%` 搬运：根据稀疏率推算，缺乏统一公开基准。
2. 案例模型与线性架构预填采用 `C=64` 分块矩阵乘：参考主流推理引擎实现，具体参数随内核版本变化。
3. H100 张量核 BF16 实测算力 `740～840 TFLOPS`：与批大小和分块策略强相关，不同负载存在波动。
4. `Split-K` 分片数动态裁定阈值（`2×SM` 数、单分片不短于 `256` 词）：基于工程实践经验，非唯一固定阈值。

### 修订记录

| 日期 | 改了什么 |
|---|---|
| `2026-11-19` | 按全系列规范修订：精简章标题、代码输出独立成块、新增诚实清单。 |
| `2026-12-19` | 修正矩阵吸收误差引用值对齐代码实测 `2.05e-15`，清理模板化过渡块。 |

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (NeurIPS 2022). arXiv:2205.14135 [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)

[2] NVIDIA. NVIDIA H100 and RTX 5090 Architecture Specifications (2023). [resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)

[3] Qwen Team. Qwen3.8-27B Model Card and Configuration. Hugging Face (2026). [huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

[4] Milakov and Gimelshein. Online normalizer calculation for softmax (2018). arXiv:1805.02867 [arxiv.org/abs/1805.02867](https://arxiv.org/abs/1805.02867)

[5] Shah et al. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (NeurIPS 2024). arXiv:2407.08608 [arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)

[6] Yang, Kautz, and Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule (ICLR 2025). [arxiv.org/abs/2412.06464](https://arxiv.org/abs/2412.06464)

[7] Kimi Team. Kimi Linear: An Expressive, Efficient Attention Architecture (2025). [arxiv.org/abs/2510.26692](https://arxiv.org/abs/2510.26692)

[8] Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (ICLR 2024). arXiv:2307.08691 [arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

[9] Dao, Haziza, Massa, and Sizov. Flash-Decoding for long-context inference. Stanford CRFM Blog (2023) [crfm.stanford.edu/2023/10/12/flashdecoding.html](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)

[10] Ye et al. FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving (MLSys 2025). arXiv:2501.01005 [arxiv.org/abs/2501.01005](https://arxiv.org/abs/2501.01005)

[11] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP 2023). arXiv:2309.06180 [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[12] DeepSeek-AI. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (2024). [arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)

[13] DeepSeek-AI. FlashMLA: Efficient Multi-head Latent Attention and Sparse Paged Kernels for Hopper GPUs. GitHub (2025) [github.com/deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)

[14] Kimi Team. Kimi K3: Open Frontier Intelligence (2026). [arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

[15] DeepSeek-AI. DeepSeek-V3 Technical Report (2024). [arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[16] DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (2026). [arxiv.org/abs/2606.19348](https://arxiv.org/abs/2606.19348)

[17] Yang et al. Flash-Linear-Attention: Efficient Triton Chunkwise and Fused Recurrent Kernels for GDN and KDA. GitHub [github.com/fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)

[18] NVIDIA. NVIDIA Hopper Architecture Whitepaper (2023). [resources.nvidia.com/en-us-ai-data-science/hopper-architecture-whitepaper](https://resources.nvidia.com/en-us-ai-data-science/hopper-architecture-whitepaper)

[19] Williams, Waterman, and Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. UCB/EECS-2008-134 [www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf)

[20] PyTorch Contributors. torch.nn.functional.scaled_dot_product_attention Documentation. PyTorch Stable Docs [pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

[21] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388 (2025). [arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

[22] Rabe and Staats. Self-attention Does Not Need O(n^2) Memory (2021). arXiv:2112.05682 [arxiv.org/abs/2112.05682](https://arxiv.org/abs/2112.05682)

---

本章代码：[`20-flash-attention/`](../20-flash-attention/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/20-flash-attention.ipynb) · 上一章：[ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md) · [目录](./README.md) · 下一章：[ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md)
