# ZTL-24｜系统｜长上下文与混合专家怎样改变账单

> **核心命题**：混合专家（MoE）和百万上下文把稠密模型的一本参数账拆成了四本，选型前必须分开算。总参数决定显存底盘，激活参数决定单步算力，并发度决定每步要搬多少权重，上下文长度决定缓存有多大。四本账算清以后，日流量决定该自建还是调 API。
>
> **使用方式与先修要求**：本篇是 L5 推理与服务系统层的收官篇。阅读前建议先熟悉算力显存算盘与键值压缩（第 06、08 篇）、跨机通信阶梯（[ZTL-12｜训练｜多卡的账和中断后续上](./12-multi-gpu.md)）与分离式推理服务（[ZTL-23｜系统｜把模型部署成服务](./23-serving.md)）。全篇围绕同一道选型题展开：支撑每天十万次携带 `200K～1M` 代码仓的多轮追问，该自建双卡 `Qwen3.8-27B`、上 32 卡万亿 MoE 集群，还是按量调用缓存 API？模型容量与覆盖率由公开配置与蒙特卡洛模拟实算，日承载上限、卡时折旧与 API 单价为经济模拟的建模参数。
>
> **动手实践**：第 1 章提供路由专家覆盖率与解码算术强度的蒙特卡洛核验脚本；第 4 章提供“200K 代码仓 8 轮追问”的经济账模拟器，算出三套方案的盈亏交点。

**主线位置**：上一篇 [ZTL-23｜系统｜把模型部署成服务](./23-serving.md) 打通了有效吞吐定容、前缀亲和路由与分离式服务。本篇将 MoE 路由、广域专家并行与三级缓存纳入统一算盘，收束 L5 推理系统层；面对超百 GB 且实时更新的企业动态知识库，下一篇 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md) 将开启 L6 应用与 Agent 工程层。

## 导读 · 先给结论

- **混合专家拆分了单参数账本：算力只认激活参，中等并发解码却需读遍总权重**。`DeepSeek-V3` 与 `Kimi K2` 单步算力取决于激活参，但解码并发升至 `B = 64` 时路由分散使专家覆盖率升至七到九成，单步需搬运 `585～743 GB` 权重；千级并发才能摊平万亿底盘，中低并发私有部署反而是 27B 稠密模型更经济[[1]](https://arxiv.org/abs/1701.06538)[[2]](https://arxiv.org/abs/2412.19437)[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[4]](https://arxiv.org/abs/2507.20534)。
- **细粒度专家忌用张量并行切碎矩阵，万亿集群标配 `DP Attention` 加 `Wide-EP` 重叠**。注意力层开 `TP = 8` 会迫使同机 8 卡克隆 8 份相同潜缓存；改走 `DP Attention` 让各卡独享请求，缓存容量直接扩增 8 倍，专家层用 `Wide-EP` 托管完整专家，靠双微批乒乓掩盖全交换并配 `EPLB` 复制热门专家[[5]](https://github.com/deepseek-ai/DeepEP)[[6]](https://github.com/deepseek-ai/EPLB)[[7]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/dp_attention.py)。
- **架构压缩缓存、系统分层卸载，两者合起来才扛得住百万上下文**。越过约 `60K` 拐点后二次方注意力算力反超前馈层；单条 1M 序列的 BF16 缓存在纯 GQA8 下达 `262.1 GB`，混合架构降到 `65.5 GB`（`Qwen3.8-27B`）与 `27.6 GB`（`Kimi K3`），再配锁页内存按层预取，`200K` 续轮首字可压到约 `250 ms`（本篇推算）[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[8]](https://arxiv.org/abs/2607.24653)[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[10]](https://arxiv.org/abs/2407.00079)。
- **商业 API 十倍阶梯价差与三年 140 倍降幅，均对应底层硬件公式**。Output 比 Input 贵 3～8 倍源于串行占带宽与显存久占，Cache Hit 打 1～2 折源于省去二次方预填；从 2023 年 `GPT-4` 输出 `$60/1M` 降到 2026 年 `Qwen3.8-Flash` 输出 `3 元/1M`（约 `$0.43`），降幅来自稀疏、低比特、缓存与硬件代际叠加[[2]](https://arxiv.org/abs/2412.19437)[[11]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。
- **自建与调 API 的盈亏平衡线，取决于日请求量能否喂饱集群固定底盘**。在 `200K` 代码仓 8 轮追问下，日低于 `1,600` 会话调缓存 API 最省；日达十万次追问（`12,500` 会话）时，双卡 27B 稠密模型加 API 混合分流比低负载 `32×H100` 省约 `68%` 预算；日超 `25,600` 会话才跨过万亿 MoE 自建线[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。

![一本参数账拆成四本，日流量决定自建还是调 API](assets/24-long-context-moe/fig-01.svg)

**与系列其他文档的分工**：算术强度与前向 `2P` 算力见 [ZTL-01｜数学｜符号、向量与矩阵乘法](./01-matmul.md) 与 [ZTL-06｜数学｜一张纸算清算力、显存与缩放](./06-compute-memory-scaling.md)，GQA/MLA 与混合注意力见 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md) 与 [ZTL-20｜系统｜减少注意力的内存搬运](./20-flash-attention.md)，位置编码与跨机带宽阶梯见 [ZTL-09｜模型｜让模型知道顺序](./09-position.md) 与 [ZTL-12｜训练｜多卡的账和中断后续上](./12-multi-gpu.md)，隐藏思考链与单机/集群系统见第 18～23 篇；百 GB 动态知识库检索移交下一篇 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md)。

## 第 1 章 · 总参数管存储，激活参数管算力

混合专家（MoE）用稀疏激活拆分了参数账本。设想一个玩具 MoE：8 个专家每词选 2 个（Top-2），总参 `80B`、激活 `20B`。预填单词算力恒为 `40 GFLOPs`；解码 `B = 1` 时读 `20B`，并发升至 `B = 8` 时覆盖率变为 $`1-(6/8)^8 \approx 90.0\%`$ （单步读约 `72B`），到 `B = 16` 时达 `99.0%`，几乎每步读遍全量 `80B`。进入 `DeepSeek-V3`（`671B / 37B`，256 选 8）后，`B = 64` 单步即读 `585B` 权重（覆盖 87% 路由专家）。

回到本篇选型目标：支撑每天十万次多轮代码追问（`12,500` 次连续 8 轮会话，携带 `200K～1M` 词元代码仓），要求续轮首字 `P95 TTFT ≤ 500 ms`、解码 `TPOT ≤ 30 ms`、单会话成本压进 `$0.08`。进入 MoE 时代，单参数账一分为二[[1]](https://arxiv.org/abs/1701.06538)[[2]](https://arxiv.org/abs/2412.19437)：**总参数量决定静态显存底盘，激活参数量决定单词算力，解码批度支配每步实际搬运的权重量**。

### 1.1 共享专家加路由专家

现代前沿架构普遍采用**常驻共享专家加细粒度路由专家**范式[[2]](https://arxiv.org/abs/2412.19437)[[4]](https://arxiv.org/abs/2507.20534)[[13]](https://arxiv.org/abs/2405.04434)：

```math
y = \sum_{i \in \mathcal{S}} u_i(x) + \sum_{j \in \mathrm{TopK}(g(x),\, k)} g_j(x)\, e_j(x)
```

首项常驻激活承接通用句法，次项仅唤醒得分最高的 $`k`$ 个窄专家加权求和。横向对比四大代表模型：

- **稠密混合标杆 `Qwen3.8-27B`（`27B / 27B`）**：64 层权重全激活（48 层 GDN 加 16 层门控 GQA），BF16 占 `54 GB`、FP8 仅 `27 GB`；单张 32 GiB `RTX 5090` 装得下 FP8（装不下 BF16），单词算力恒为 `54 GFLOPs`[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- **细粒度稀疏标杆 `DeepSeek-V3`（`671B / 37B`）**：MoE 层设 `1` 个共享专家与 `256` 个路由专家（中间维 `2048`），每词选 `8` 个，激活比 `5.5%`，单词算力 `74 GFLOPs`[[2]](https://arxiv.org/abs/2412.19437)。
- **万亿稀疏标杆 `Kimi K2`（`1T / 32B`）**：设 `1` 个共享专家与 `384` 个路由专家，每词选 `8` 个，单词算力 `64 GFLOPs`[[4]](https://arxiv.org/abs/2507.20534)。
- **超大规模标杆 `Kimi K3`（`2.8T / 104B`）**：从 `896` 个路由专家选 `16` 个，FP8 静态底盘约 `2.8 TB`、单词算力约 `208 GFLOPs`，适合云端百卡共享池[[8]](https://arxiv.org/abs/2607.24653)。

### 1.2 并发一高就要读遍权重

预填阶段单词算力恒为 $`2\Psi_{\mathrm{act}}`$ ；但解码阶段连续批处理把 $`B`$ 个会话的当前词元拼成一拍过门控，均衡路由下任一专家至少命中一次的覆盖率为：

```math
P_{\mathrm{cov}}(B) = 1 - \left(1 - \frac{k}{E}\right)^B
```

只要某专家被批内 1 个词元选中，整块权重就必须从 HBM 读入片上。设常驻参数为 $`\Psi_{\mathrm{shared}}`$，路由池为 $`\Psi_{\mathrm{routed}}`$，FP8 下活跃权重读取量与算术强度为：

```math
W_{\mathrm{read}}(B) = \Psi_{\mathrm{shared}} + P_{\mathrm{cov}}(B)\,\Psi_{\mathrm{routed}}, \qquad \mathrm{AI}_w(B) = \frac{2 B \Psi_{\mathrm{act}}}{W_{\mathrm{read}}(B)}
```

代入 `DeepSeek-V3`：`B = 1` 时仅读 `37.0 GB`，`B = 16` 已达 `277.2 GB`（`Kimi K2` 为 `294.1 GB`），`B = 64` 覆盖率达 `86.9%`、单步需搬 `585.2 GB`（`Kimi K2` 为 `743.1 GB`），算术强度停在 `8.1 FLOPs/Byte`（远低于 H100 FP8 约 `590 FLOPs/Byte` 脊点）；`B = 128` 分别升至 `659.8 GB` 与 `933.2 GB`，接近全量。反观 `Qwen3.8-27B`，从 `B = 1` 到 `B = 64` 权重读取恒为 `27.0 GB`，算术强度线性升至 `128.0 FLOPs/Byte`，并自带 MTP 头支持投机解码[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)（见 [ZTL-22｜系统｜让草稿减少解码开销](./22-speculative.md)）。

![B = 64 时，DeepSeek-V3 每步要读 585.2 GB 权重](assets/24-long-context-moe/fig-02.svg)

| 评估维度（FP8 权重口径） | `Qwen3.8-27B`（稠密混合） | `DeepSeek-V3`（细粒度） | `Kimi K2`（万亿稀疏） | `Kimi K3`（超大规模） |
|---|---|---|---|---|
| 总参 / 激活参（路由规格） | `27B / 27B`（全激活） | `671B / 37B`（1+256 选 8） | `1000B / 32B`（1+384 选 8） | `2.8T / 104B`（896 选 16） |
| 静态底盘 / 单词前向算力 | `27.0 GB` / `54 GFLOPs` | `671.0 GB` / `74 GFLOPs` | `1000.0 GB` / `64 GFLOPs` | 约 `2.8 TB` / 约 `208 GFLOPs` |
| `B = 1` 单步权重读取 | `27.0 GB`（100% 权重） | `37.0 GB`（3.1% 专家） | `32.0 GB`（2.1% 专家） | 仅读激活子集，难摊租卡费 |
| `B = 64` 活跃权重与强度 | `27.0 GB`（`128.0 F/B`） | `585.2 GB`（仅 `8.1 F/B`） | `743.1 GB`（仅 `5.5 F/B`） | 读 TB 级权重，本篇未逐项复算 |
| `B = 1024` 活跃权重与强度 | `27.0 GB`（`2048.0 F/B`） | `671.0 GB`（`112.9 F/B`） | `1000.0 GB`（`65.5 F/B`） | 靠百卡千级并发池摊薄底盘 |

### 1.3 用模拟核验覆盖率

下方脚本同时运行解析公式与无放回抽样模拟，复现稠密混合模型与细粒度 MoE 的批缩放差异：

*稠密混合 Qwen3.8-27B 与细粒度 MoE 活跃专家覆盖率及解码权重算术强度模拟*

```python
import random

def sim_moe_reuse(name, psi_tot, psi_act, e_num, k_sel, batches, trials=400):
    rng = random.Random(2026)
    psi_routed = 0.0 if e_num == 1 else (psi_tot - psi_act) / (1.0 - k_sel / e_num)
    psi_shared = psi_tot - psi_routed
    print(f"=== {name} (总参={psi_tot:g}B, 激活={psi_act:g}B, 常驻={psi_shared:.2f}B, {e_num}选{k_sel}) ===")
    for b in batches:
        p_cov = 1.0 if e_num == 1 else 1.0 - (1.0 - k_sel / e_num) ** b
        sim_cov = 1.0 if e_num == 1 else sum(
            len({e for _ in range(b) for e in rng.sample(range(e_num), k_sel)})
            for _ in range(trials)
        ) / (trials * e_num)
        w_gb = psi_shared + p_cov * psi_routed  # FP8 口径: 1 Byte/param
        ai = (2.0 * b * psi_act) / w_gb
        print(f"B={b:4d} | 覆盖={100*p_cov:5.1f}% (模拟={100*sim_cov:5.1f}%) | "
              f"读权重={w_gb:6.1f} GB | 算术强度={ai:6.1f} F/B")

sim_moe_reuse("Qwen3.8-27B",   27.0, 27.0,   1, 1, [1, 64, 1024])
sim_moe_reuse("DeepSeek-V3",  671.0, 37.0, 256, 8, [1, 16, 64, 128, 1024])
sim_moe_reuse("Kimi K2",     1000.0, 32.0, 384, 8, [1, 16, 64, 128, 1024])
```

*输出*

```text
=== Qwen3.8-27B (总参=27B, 激活=27B, 常驻=27.00B, 1选1) ===
B=   1 | 覆盖=100.0% (模拟=100.0%) | 读权重=  27.0 GB | 算术强度=   2.0 F/B
B=  64 | 覆盖=100.0% (模拟=100.0%) | 读权重=  27.0 GB | 算术强度= 128.0 F/B
B=1024 | 覆盖=100.0% (模拟=100.0%) | 读权重=  27.0 GB | 算术强度=2048.0 F/B
=== DeepSeek-V3 (总参=671B, 激活=37B, 常驻=16.55B, 256选8) ===
B=   1 | 覆盖=  3.1% (模拟=  3.1%) | 读权重=  37.0 GB | 算术强度=   2.0 F/B
B=  16 | 覆盖= 39.8% (模拟= 39.8%) | 读权重= 277.2 GB | 算术强度=   4.3 F/B
B=  64 | 覆盖= 86.9% (模拟= 87.0%) | 读权重= 585.2 GB | 算术强度=   8.1 F/B
B= 128 | 覆盖= 98.3% (模拟= 98.3%) | 读权重= 659.8 GB | 算术强度=  14.4 F/B
B=1024 | 覆盖=100.0% (模拟=100.0%) | 读权重= 671.0 GB | 算术强度= 112.9 F/B
=== Kimi K2 (总参=1000B, 激活=32B, 常驻=11.40B, 384选8) ===
B=   1 | 覆盖=  2.1% (模拟=  2.1%) | 读权重=  32.0 GB | 算术强度=   2.0 F/B
B=  16 | 覆盖= 28.6% (模拟= 28.6%) | 读权重= 294.1 GB | 算术强度=   3.5 F/B
B=  64 | 覆盖= 74.0% (模拟= 74.0%) | 读权重= 743.1 GB | 算术强度=   5.5 F/B
B= 128 | 覆盖= 93.2% (模拟= 93.2%) | 读权重= 933.2 GB | 算术强度=   8.8 F/B
B=1024 | 覆盖=100.0% (模拟=100.0%) | 读权重=1000.0 GB | 算术强度=  65.5 F/B
```

这份脚本最容易算错的是反推路由专家池总量的代数式 `(psi_tot - psi_act) / (1.0 - k_sel / e_num)`。不能直接拿总参减去激活参充当路由池，因为激活参 `37B` 里除了常驻注意力与共享专家外，已经包含了当步选中的 `8/256` 路由专家。除以未激活比例 $`248 / 256`$ 后，才能精确还原出 `DeepSeek-V3` 的 `654.45B` 路由池与 `16.55B` 常驻底座。

再看蒙特卡洛核对项：每个词元内部调用无放回抽样 `rng.sample(range(e_num), k_sel)` 选出 8 个互异专家，跨词元独立求并集。400 次随机试验测得的覆盖率与闭式解偏差不超过 `0.1%`。输出证实了 `B = 64` 时的反差：27B 稠密模型的算术强度已升至 `128.0 F/B`，而 `DeepSeek-V3` 与 `Kimi K2` 分别卡在 `8.1 F/B` 与 `5.5 F/B` 的重度带宽受限区。

> **工程陷阱：看 MoE 激活参仅 `32B～37B`，便照搬 27B 稠密模型的双卡经验估算备卡数**。总参决定显存底盘且 `B = 64` 单步访存已升至六七百 GB，少量卡装不下权重、凑卡后中低并发解码延迟也远超预期。应按总参数加峰值缓存定容，中低并发私有部署优先考虑 27B 稠密模型[[2]](https://arxiv.org/abs/2412.19437)[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

## 第 2 章 · 专家并行的账在通信

单台 `8×H100 80GiB` 十进制总显存仅 `687.2 GB`，装入 `671 GB` 权重后所剩无几；承接千级全局并发摊薄底盘必须跨 32 至 128 卡集群，但照搬张量并行（TP）会让注意力缓存与专家矩阵双双受损。

### 2.1 注意力层不必复制缓存

多头潜注意力（MLA）让全部 128 个查询头共享一份 512 维潜向量加 64 维旋转键，无法沿头维再切开[[2]](https://arxiv.org/abs/2412.19437)[[13]](https://arxiv.org/abs/2405.04434)。若注意力层开机内 `TP = 8`，同机 8 卡处理同批请求时必须各自重复存同一份潜缓存，把 MLA 省下的显存 8 倍克隆掉[[7]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/dp_attention.py)。改用**数据并行注意力**（`DP Attention`）后，4 机 `32×H100` 在注意力与共享专家段走 `DP = 32`：每卡各自承接 32 个本地词元凑齐 `B = 1024` 全局并发，每卡只存自家子批的 1 份潜缓存，容量直接扩大 8 倍。

### 2.2 专家切开后靠重叠藏通信

`DeepSeek-V3` 的 256 个路由专家中间维仅 `2048`[[2]](https://arxiv.org/abs/2412.19437)，若用 `TP = 32` 会被切碎成宽 64 的碎片喂不饱张量核。改走**大专家并行**（`Wide-EP`），`EP = 32` 时每卡托管 `8` 个完整专家，经两轮全交换收发词元[[5]](https://github.com/deepseek-ai/DeepEP)：

- **分发全交换（`Dispatch All-to-All`）**：将激活量化为 FP8 发往目标卡，配合节点级去重转发（命中远端同机多专家网卡只发 1 份，落地走 NVLink 扇出）削减跨机流量。
- **合并全交换（`Combine All-to-All`）**：各卡分组矩阵乘算完本地专家后，经第二次全交换把 BF16 结果发回原 DP 卡。

按单卡 32 词、每词 8 专家估算，节点去重后单层收发约 `1.86 MB`、全 58 层 MoE 累计 `108 MB`，在 400G RDMA（实效约 `45 GB/s`）上全交换约 `2.40 ms`[[5]](https://github.com/deepseek-ai/DeepEP)[[6]](https://github.com/deepseek-ai/EPLB)；若单步计算约 `2.5 ms`，串行相加会使吞吐减半。**双微批乒乓重叠**把本地词元拆成 A、B 两批，计算流处理微批 B 的注意力和共享专家时通信流同步传输微批 A，将通信藏进计算；**动态专家负载均衡**（`EPLB`）把热门专家复制到多节点防止单卡成木桶短板[[6]](https://github.com/deepseek-ai/EPLB)：

```math
t_{\mathrm{step}} \approx \max\!\left(t_{\mathrm{comp}},\, t_{\mathrm{comm}}\right), \qquad t_{\mathrm{comp}} \ge t_{\mathrm{comm}}
```

![清除缓存冗余与通信掩盖：DP + Wide-EP 的双微批设计](assets/24-long-context-moe/fig-03.svg)

| 32 卡集群切分架构 | 单专家矩阵形状与算子饱满度 | MLA 潜缓存 / 线性态冗余度 | 跨机通信暴露与热点抗性 |
|---|---|---|---|
| 纯张量并行（`TP=32`） | 切碎至 `7168×64`，核心严重饥饿 | 全网复制 32 份，缓存池耗尽 | 每层 4 次跨机全归约串行阻塞 |
| 机内 `TP=8` 注意力 + `EP=32` | 保留完整 `7168×2048`，矩阵饱满 | 机内重复存 8 份，损失 `87.5%` 容量 | 机内全归约叠加跨机全交换等待 |
| `DP=32` 注意力 + `Wide-EP=32` + `EPLB` | 保留完整 `7168×2048`，分组乘满载 | 仅存 1 份（零冗余），容量涨 8 倍 | 双微批乒乓零暴露 + 热门专家多副本 |

### 2.3 通信能藏住的底线

双微批乒乓重叠的前提是通信与计算时间吻合[[5]](https://github.com/deepseek-ai/DeepEP)：配齐 NVLink 和 400G RDMA 时 `2.40 ms` 全交换能藏进计算；换普通以太网则带宽低、抖动大，GPU 大半时间在等网卡。

> **工程陷阱：在普通以太网多机环境强开跨机 `Wide-EP`，或长期关闭 `EPLB` 动态重平衡**。TCP 抖动与带宽不足破坏掩盖条件，叠加流量偏斜拖慢全交换，导致卡数翻四倍但 `TPOT` 不降反升。跨机 `Wide-EP` 必须配 200G/400G RDMA 与 `EPLB` 冗余副本[[5]](https://github.com/deepseek-ai/DeepEP)[[6]](https://github.com/deepseek-ai/EPLB)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。

## 第 3 章 · 百万上下文先算 KV 账

[ZTL-09｜模型｜让模型知道顺序](./09-position.md) 说明调整位置编码可在数学上支持百万下标，但要把 `200K～1M` 代码仓多轮问答压进几百毫秒，必须同时过预填算力、缓存容量与跨轮卸载三道关。

### 3.1 预填算力随长度平方增长

预填是输入端的第一道瓶颈。在全局注意力模型里，注意力算力随长度平方增长，前馈算力随长度线性增长。设预填长度为 $`S`$，激活参数为 $`\Psi_{\mathrm{act}}`$，层数为 $`L`$，注意力宽度为 $`d_{\mathrm{attn}}`$，按因果掩码计，预填总算力约为：

```math
F_{\mathrm{prefill}}(S) = 2\Psi_{\mathrm{act}} S + 2 L d_{\mathrm{attn}} S^2
```

两项相等时出现反超拐点：$`S^\star = \Psi_{\mathrm{act}} / (L d_{\mathrm{attn}})`$。以 `Qwen3-32B` 计算（激活 32.7B、64 层、注意力宽度 8192），拐点约为 6.2 万词元。到 1M 长度时，二次方注意力占总算力的 94%，即使按 H100 的稠密峰值 989 TFLOPS 计算，也要约 19 分钟[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)[[14]](https://arxiv.org/abs/2505.09388)。

系统侧的解法是条纹环形上下文并行：各卡分片处理序列，沿环路传递键值块，把一条长序列的预填摊到多张卡上[[15]](https://arxiv.org/abs/2310.01889)[[16]](https://arxiv.org/abs/2311.09431)。

架构侧的解法是减少做全局注意力的层，或让每层只看一部分词。Qwen3.8-27B 把 64 层里的 48 层换成线性复杂度的门控 DeltaNet（GDN），Kimi K3 把 93 层里的 69 层换成 KDA，都约占四分之三[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[17]](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)。DeepSeek-V4 混合压缩稀疏注意力与重度压缩注意力，报告称 1M 上下文下 V4-Pro 的单词推理算力只需 V3.2 的 27%[[18]](https://arxiv.org/abs/2606.19348)。

### 3.2 每词缓存怎样一代代变小

统一按 BF16 存 KV、FP32 存线性层状态，对比单条 1M 词元序列的缓存体积（十进制 GB）：

- **纯 GQA8 基线（`Qwen3-32B`）**：64 层每词 `256 KiB`，单条 1M 高达 `262.1 GB`，超 3 张 H100 显存[[14]](https://arxiv.org/abs/2505.09388)。
- **潜空间压缩（`DeepSeek-V3` MLA）**：61 层每词 576 数，单条 1M 占 `70.3 GB`（FP8 减半至 `35.1 GB`）[[2]](https://arxiv.org/abs/2412.19437)。
- **3:1 线性混合（`Qwen3.8-27B`）**：48 层 GDN 定长状态合计 `144 MiB`，16 层全局注意力每词 `64 KiB`，单条 1M 占 `65.5 GB`[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- **线性混合加 MLA（`Kimi K3`）**：69 层 KDA 定长状态按配置合计 `414 MiB`，24 层 MLA 每词 576 数，单条 1M 占 `27.6 GB`[[17]](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)[[19]](https://arxiv.org/abs/2510.26692)。

KDA 定长状态逐词原地更新，形状固定而不随上下文变长[[19]](https://arxiv.org/abs/2510.26692)：

```math
S_t = (I - \beta_t k_t k_t^\top)\mathrm{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top
```

**DeepSeek-V4 系列**走另一条路：减少产出缓存的层。按 V4.1-Flash 的配置，40 层里只有第 2、8、14、20 层产出 KV，其余层从这几层取用[[20]](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)。V4 报告给出的口径是：1M 上下文下 V4-Pro 的 KV 缓存只有 V3.2 的 10%[[18]](https://arxiv.org/abs/2606.19348)。V3.2 与 V3 同为每词 576 个数，据此估算单条 1M 序列约 `7 GB`（本篇推算，未实测）。

![架构压缩把 1M 缓存从 262.1 GB 压到 27.6 GB](assets/24-long-context-moe/fig-04.svg)

对照上图可以看出，架构压缩把 1M 缓存从 262.1 GB 压到几十 GB，但单靠它还不够：几十 GB 仍然占掉大半张卡，多轮会话的间隙里也不能一直占着。系统侧要配合分层卸载。以 Qwen3.8-27B 用 FP8 存全局层缓存为例，`200K` 历史前缀占 `6.55 GB`，再加 `144 MiB` 的 GDN 状态快照。

经单卡 PCIe 5.0 锁页通道（实效约 `55 GB/s`）回填这批缓存约需 `120 ms`。推理引擎用独立的拷贝流，在第 $`\ell`$ 层计算时预取第 $`\ell + 1`$ 层的缓存，把回填藏在计算背后。加上新问题的预填，续轮首字约 `250 ms`（本篇推算），而冷启动重算 200K 前缀要十几秒。

### 3.3 放不下就分层卸载

多轮间隙缓存常驻显存会挤占并发，驱逐后重算又要等十几秒，解法是热-温-冷三级分层卸载配逐层异步预取[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[10]](https://arxiv.org/abs/2407.00079)：

- **L1 热层（GPU HBM3，`3.35 TB/s`）**：只驻留当前活跃批次页块，算完后台异步刷至主存。
- **L2 温层（主机锁页内存，单卡约 `52～63 GB/s`）**：托管几分钟内回来的会话，续轮逐层异步预取把 `200K` 首字压至约 `250 ms`（本篇推算）[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)。
- **L3 持久层（NVMe SSD）**：保存跨小时、跨天公共前缀；混合架构另存线性层块边界快照，滑动窗口层（128 词）短命缓存不落盘、未命中直接重算[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[20]](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)。

| 百万上下文三道瓶颈 | 纯 GQA 在 1M 下的量级 | 架构减负 | 系统解法 |
|---|---|---|---|
| 1. 预填算力 | 过约 6.2 万词反超前馈层；1M 时注意力占 `94%` | 约四分之三层换成 GDN / KDA；V4 压缩稀疏注意力 | 条纹环形上下文并行摊至多卡 |
| 2. 缓存容量 | `Qwen3-32B` 单条 1M 占 `262.1 GB` | `Qwen3.8-27B` `65.5 GB`；`Kimi K3` `27.6 GB`；V4 约 V3.2 的 `10%` | 分页缓存 + `DP Attention` 零克隆 |
| 3. 跨轮重算 | 驱逐后重算 `200K` 前缀要十几秒 | 线性层定长状态只需存块边界快照 | `HiCache` 锁页按层预取（约 `250 ms`）+ SSD 持久层 |

> **工程陷阱：开启 `HiCache` 时未配锁页内存，或漏存线性层状态快照**。可分页内存需经中转缓冲导致回填带宽大跌，线性层漏快照则无法按词回退致输出异常。必须预留大页锁页内存池并按块边界保存状态快照[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)。

## 第 4 章 · 自建还是调用 API，看利用率

主流云平台价目表呈现四条一致规律：输出单价是未命中输入的 `3～8` 倍、前缀命中低至 `1～2` 折、超 `128K～256K` 阶梯加价，且三年来低价档模型输出单价累计下降约 `140` 倍[[2]](https://arxiv.org/abs/2412.19437)[[11]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)。

### 4.1 价目表里的硬件账

- **为何 Output 贵 3～8 倍**？预填并行算完几十毫秒即释放，输出逐词串行重扫数百 GB 权重并占 HBM 槽位十余秒（含 `<think>` 思考词）[[11]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。
- **为何 Prefix Cache Hit 仅 1～2 折**？命中 L2/L3 池直接省去二次方预填，仅余 DDR5/NVMe 折旧与毫秒级拉取带宽[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[10]](https://arxiv.org/abs/2407.00079)。
- **为何超 `128K` 阶梯加价**？输入过 `60K` 平方增长，输出长缓存又压低并发，总权重由更少请求分摊[[15]](https://arxiv.org/abs/2310.01889)。

三年输出单价下降约 `140` 倍（从 2023-03 `GPT-4` 的 `$60/1M` 到 2026-08 `Qwen3.8-Flash` 的 `3 元/1M ≈ $0.43`，注：两端不在同一能力档），在单卡小时折旧与供电成本基本持平的前提下，来自稀疏激活、低比特量化、分离式缓存与硬件代际叠加（公开资料无可靠拆分，本篇不做定量归因）[[2]](https://arxiv.org/abs/2412.19437)[[11]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)。

| 时间与标杆模型 | 输入 / 输出目录价（每百万词） | 核心架构与缓存代际特征 | 相对 2023 基线的物理降本杠杆 |
|---|---|---|---|
| 2023-03 `GPT-4` | `$30.00` / `$60.00`（1:2） | 初代巨型架构 + 高精度权重 + 8K 窗 | `1.0×` 历史价格基线 |
| 2024-12 `DeepSeek-V3` | `$0.27`（命中 `$0.07`）/ `$1.10` | 671B/37B 细粒度 MoE + MLA + FP8 | 输出降 `54.5×`；DP+EP 叠磁盘前缀缓存 |
| 2026-08 `Qwen3.8-Flash` | `1 元 ≈ $0.14` / `3 元 ≈ $0.43`（1:3） | 低价轻量模型配前缀缓存 | 输出累计降 `140×`；输入累计降逾 `210×` |

### 4.2 日流量决定集群还是 API

针对“200K 代码仓连续追问 8 轮（每轮新增 `1K`、输出 `500` 词，首轮命中 `80%`、续轮 `98%`）”，下方脚本在统一建模参数（API `$0.30/$0.03/$1.20` 每 M、GPU `$2.50/卡时`、潮汐系数 `eta = 0.55`）下同台对比三套方案[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)：

*200K 代码仓连续 8 轮追问场景下商业缓存 API 与两档自建集群的盈亏平衡模拟器*

```python
import math

GPU_USD_DAY = 2.50 * 24.0   # H100 全包折旧含电费: $2.50/卡时 = $60/卡天
REPO_TOK, TURNS, Q_TOK, OUT_TOK = 200_000, 8, 1_000, 500

def session_tokens(repo_hit=0.80, hist_hit=0.98):
    miss, hit = REPO_TOK * (1.0 - repo_hit) + Q_TOK, REPO_TOK * repo_hit
    for r in range(1, TURNS):
        hist = REPO_TOK + r * (Q_TOK + OUT_TOK)
        miss += hist * (1.0 - hist_hit) + Q_TOK
        hit  += hist * hist_hit
    return miss / 1e6, hit / 1e6, (TURNS * OUT_TOK) / 1e6

miss_m, hit_m, out_m = session_tokens()
api_sess = miss_m * 0.30 + hit_m * 0.03 + out_m * 1.20  # 缓存API: $0.30/$0.03/$1.20 每M
no_cache = (miss_m + hit_m) * 0.30 + out_m * 1.20       # 破坏前缀全Miss时的冤枉钱对照
print(f"单次8轮会话: Miss={miss_m*1e3:.1f}K, Hit={hit_m*1e3:.1f}K(占95.3%), Out={out_m*1e3:.1f}K")
print(f"API单会话成本: 开启缓存=${api_sess:.4f} vs 头部塞动态时间戳全Miss=${no_cache:.4f} (贵{no_cache/api_sess:.1f}倍)")

# 自建实例池规格: (方案名, 每组H100卡数, 扣除潮汐eta=0.55后单组日承载8轮会话上限)
pools = [("2xH100 Qwen3.8-27B", 2, 2800), ("32xH100 万亿MoE", 32, 36000)]
print(f"盈亏平衡点: 2xH100跨过 {120/api_sess:.0f} 会话/天; 32xH100跨过 {1920/api_sess:.0f} 会话/天")
for sess_d in [500, 2500, 12500, 35000, 100000]:
    turns_k = sess_d * TURNS // 1000
    nq = math.ceil(sess_d / pools[0][2])
    cq = (nq * pools[0][1] * GPU_USD_DAY) / sess_d
    nm = math.ceil(sess_d / pools[1][2])
    cm = (nm * pools[1][1] * GPU_USD_DAY) / sess_d
    print(f"日追问={turns_k:4d}K次({sess_d:6d}会话) | API=${api_sess:.3f} | 2xH100(x{nq:2d})=${cq:.3f} | 32xH100(x{nm})=${cm:.3f}")
```

*输出*

```text
单次8轮会话: Miss=76.8K, Hit=1573.2K(占95.3%), Out=4.0K
API单会话成本: 开启缓存=$0.0750 vs 头部塞动态时间戳全Miss=$0.4998 (贵6.7倍)
盈亏平衡点: 2xH100跨过 1599 会话/天; 32xH100跨过 25584 会话/天
日追问=   4K次(   500会话) | API=$0.075 | 2xH100(x 1)=$0.240 | 32xH100(x1)=$3.840
日追问=  20K次(  2500会话) | API=$0.075 | 2xH100(x 1)=$0.048 | 32xH100(x1)=$0.768
日追问= 100K次( 12500会话) | API=$0.075 | 2xH100(x 5)=$0.048 | 32xH100(x1)=$0.154
日追问= 280K次( 35000会话) | API=$0.075 | 2xH100(x13)=$0.045 | 32xH100(x1)=$0.055
日追问= 800K次(100000会话) | API=$0.075 | 2xH100(x36)=$0.043 | 32xH100(x3)=$0.058
```

逐段复核这份经济模拟器，先看 `session_tokens()` 算出的累计输入词数。代码仓本身虽只有 `200K` 词，但连续 8 轮追问每轮都要重带全量上文，整场会话累计输入达 `1,650.0K` 词（是单仓体积的 `8.25 倍`）。其中 `1,573.2K` 词（占 `95.3%`）命中 1 折前缀缓存，把 API 账单稳压在 `0.0750 美元`。一旦头部混入动态时间戳导致全未命中，单次会话跳升 `6.7 倍`至 `0.4998 美元`。

再看 `pools` 表中潮汐系数 $`\eta = 0.55`$ 的容量折算逻辑。若按 80% 水位稳态 `Goodput` 全天 24 小时满跑，单台 `2×H100` 理论日极限约 `5,090` 场会话，`32×H100` 可达约 `65,450` 场。

但真实研发流量呈现 1：8 的昼夜与周末波峰波谷。白天编码高峰必须留足瞬时并发槽位，深夜与双休日空置的包月 GPU 仍照常计提 `60 美元/卡天` 折旧与基础电费。将理论满载上限乘入潮汐系数 $`\eta = 0.55`$，才折算出真实的日承载上限 `2,800` 场与 `36,000` 场，再用日租金除以单会话 API 成本 0.075 美元，得出约 `1,600` 与约 `25,600 会话/天`两道平衡点（输出为 1599 与 25584）。

![日流量过约 1,600 会话，自建双卡就比 API 省；32 卡集群要过约 25,600](assets/24-long-context-moe/fig-05.svg)

输出最后五行是五档日流量下的单会话成本。日 500 会话时，双卡每会话 0.240 美元、32 卡 3.840 美元，都比 API 贵。日 2,500 会话时双卡降到 0.048 美元，32 卡仍要 0.768 美元。日 35,000 会话时双卡 0.045 美元、32 卡 0.055 美元，两档自建都低于 API；日 100,000 会话时分别是 0.043 与 0.058 美元，双卡方案要开 36 组。

两道盈亏分水岭给出了明确选型结论：首道在 `1,600 会话/天`（日追问 `1.28 万` 次），低于此线直接调商业缓存 API 最省，跨过后日租 `$120` 的双卡 `Qwen3.8-27B` 可压至 `$0.048/会话`；第二道在 `25,600 会话/天`（日追问 `20.48 万` 次）。在日十万次追问（`12,500` 会话）规模下，独租 `32×H100` 负载率仅 `34.7%`（`$0.154/会话`），最优方案是**混合分流**：4 台双卡 `Qwen3.8-27B` 消化 `85%` 常规单、15% 跨模块难题走云端 MoE 缓存 API，日账单仅约 `$621`，比盲上 32 卡省 `67.7%`。

> **工程陷阱：在 System Prompt 顶部塞入秒级动态时间戳或随机请求 ID**。顶部变动一字会让后方二十万词前缀匹配全断，8 轮追问 API 账单立涨 `6.7` 倍（单会话升至 `$0.500`）。必须严守“静态指令置顶、历史居中、动态时间与新问题垫底”的拼接顺序[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[10]](https://arxiv.org/abs/2407.00079)。

## 第 5 章 · 系统层总账与投产清单

至此 **L5 推理与服务系统层**（第 19～24 篇）全部收官。本章归档全层六级降本提速总账、8 项上线核对清单与 5 道定量自测题。

### 5.1 总账与上线前核对清单

![L5 六篇各管一处开销，合起来才是一张推理账](assets/24-long-context-moe/fig-06.svg)

> **上线核对清单：投产混合专家（MoE）与百万级长上下文服务前必查 8 项**
>
> - **双参数账本分立核算**。备卡显存按总参数加并发缓存定容，解码带宽代入覆盖率 $`1 - (1 - k/E)^B`$ [[2]](https://arxiv.org/abs/2412.19437)[[4]](https://arxiv.org/abs/2507.20534)。
> - **潜缓存与混合态开启 `DP Attention`**。部署 MLA 类模型启用 `--enable-dp-attention`，避免同机 `TP=8` 克隆 8 份潜缓存[[7]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/dp_attention.py)[[8]](https://arxiv.org/abs/2607.24653)。
> - **细粒度专家绑定 `Wide-EP`、RDMA 与 `EPLB`**。保留完整矩阵厚度，配 200G/400G RDMA 跑双微批重叠并开启热门专家多副本[[5]](https://github.com/deepseek-ai/DeepEP)[[6]](https://github.com/deepseek-ai/EPLB)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。
> - **超 `60K` 长输入配线性稀疏或环形切分**。越过 `60K` 拐点的冷导入采用线性混合、稀疏注意力或条纹环形并行[[15]](https://arxiv.org/abs/2310.01889)[[16]](https://arxiv.org/abs/2311.09431)[[18]](https://arxiv.org/abs/2606.19348)。
> - **三级卸载强制锁页内存与按层预取**。开启 `HiCache` 或 `Mooncake` 时预留大页锁页内存并绑定独立 DMA 流做逐层重叠[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)[[10]](https://arxiv.org/abs/2407.00079)。
> - **异构缓存按生命周期分池治理**。线性层按块边界存状态快照，滑动窗口层短命缓存不落持久层[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[20]](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)。
> - **提示词严守静态前缀置顶契约**。动态时间戳与本轮提问移至末尾，守住 `>90%` 前缀命中率[[9]](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)。
> - **对照日流量平衡线选定部署模式**。代入潮汐系数核对双卡池（`1,600 会话/天`）与 32 卡 MoE 池（`25,600 会话/天`）盈亏线[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。

### 5.2 自测题与参考解析

**自测题 1（万亿 MoE 活跃覆盖率与解码算术强度）**。`Kimi K2` 总参 `1,000B`、激活 `32B`（常驻 `11.40B`、路由池 `988.60B`，384 选 8）[[4]](https://arxiv.org/abs/2507.20534)。均匀路由与 FP8 下，求 `B = 64` 时的专家覆盖率、单步权重读取量与算术强度（取 $`(376/384)^{64} \approx 0.2599`$ ）。

**参考解析**：覆盖率 `74.01%`，单步读 FP8 权重 `743.1 GB`，单步算力 `4,096 GFLOPs`，算术强度仅 `5.51 FLOPs/Byte`。

**自测题 2（MLA 误开 `TP=8` 与改开 `DP Attention` 槽位对比）**。在 `32×H100`（每卡净剩 `50.0 GB`）运行 `DeepSeek-V3`，单条 `200K` FP8 MLA 缓存占 `7.027 GB`[[2]](https://arxiv.org/abs/2412.19437)[[7]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/dp_attention.py)。求机内 `TP = 8` 与全网 `DP = 32` 最多常驻条数。

**参考解析**：`TP = 8` 4 组共 `28` 条；改 `DP = 32` 零重复独享，扩增 8 倍至 `224` 条。

**自测题 3（三种架构在 1M 词元下的缓存对账）**。单条 1M 序列（BF16 KV、FP32 线性态），计算 `Qwen3-32B`（`262,144 B/词`）、`Qwen3.8-27B`（`65,536 B/词` 加 `144 MiB` GDN）与 `Kimi K3`（`27,648 B/词` 加 `414 MiB` KDA）体积及缩减倍数[[3]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[14]](https://arxiv.org/abs/2505.09388)[[17]](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)。

**参考解析**：分别为 `262.14 GB`、`65.69 GB` 与 `28.08 GB`，`Kimi K3` 较纯 GQA 缩减约 `9.3` 倍。

**自测题 4（头部动态时间戳破坏缓存的日账单差额）**。按 `Qwen3.8-Flash` 目录价（输入 `1.0 元`、命中 `0.2 元`、输出 `3.0 元/1M`）日跑 `10,000` 次 8 轮会话（总输入 `1.65M`、输出 `4.0K`）[[11]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)，求全未命中与 `95%` 命中的日费用差额。

**参考解析**：全未命中日耗 `16,620 元`，`95%` 命中日费 `4,080 元`，挪动一行时间戳每天净省 `12,540 元`（`75.5%`）。

**自测题 5（混合分流 vs 纯自建 32 卡年省核算）**。日均 `12,500` 次会话，对比包月 `32×H100`（`$1,920/天`）与 `4` 台 `2×H100`（`$120/天/台`，承接 `85%`）加 `15%` 调 `$0.075` API 的年差额。

**参考解析**：混合方案日费 `$620.63`，全年净省 `$474,272`（`67.7%`）。

### 5.3 接下来的问题在哪

合上本篇，L5 推理与服务系统层六篇工程拼图全部齐备。进入真实企业生产业务时，多仓库源码、微服务手册与实时工单库动辄高达上百 GB 乃至 TB 级（十亿至百亿词元）：既装不进百万窗口，实时更新也会不断打破静态前缀，塞入过多无关背景还易诱发事实幻觉。下一篇 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md) 正式跨入 L6 应用与 Agent 工程层，构建高召回混合检索漏斗。

> **2026-12 前沿补充（MiniMax-M4 的 MSA2 与模态分离 MoE）**：2.74T 总参 / 66B 激活的 MiniMax-M4 在长上下文与 MoE 两条主线上再推进一步[[21]](https://arxiv.org/abs/2612.11484)：① 注意力 **MSA2** 采用 128:1 共享 KV 与 192 维无旋转 Value（避开 VO-RoPE 低精度逆旋转舍入误差），68 层 FP8 每词元仅占 **17.0 KiB**（$`68\times 256\text{ B}`$ ），且 16-token 稀疏块恰好等于 **4 KiB** NVMe 物理页（1:1 零读放大），配合 2 层前瞻与开源 **MFlashKV** 直接从 SSD 读取 128 块（每步 2,048 token）；② 多模态 MoE 把 384 路由专家的负载均衡按模态拆分——文本保持因果偏置路由加有界计数，视觉 token 改用块级 **Expert-Choice**（$`c_B = \min(\lceil k|B|/E\rceil, |B|)`$ ），消除图像空间热点且不污染文本统计。截至 2026-12-12 仅开源报告与 MSA/MFlashKV 代码，权重待发布。

### 5.4 诚实清单与修订记录

**未核实与有时效的说法**：

1. **「Qwen3.8-Flash 输入 1 元 / 输出 3 元每百万词」**：云厂商目录价查询于 2026-11-18，以最新官网报价为准。
2. **「三年输出单价累计下降约 140 倍」**：基于 2023 年 `GPT-4` 与 2026 年 `Qwen3.8-Flash` 公开目录价，两端不在同一能力档。
3. **「`1,600` 与 `25,600` 会话/天盈亏平衡点」**：依赖 `eta = 0.55` 与 GPU 包月折旧参数，需代入实际潮汐曲线重算。
4. **「DeepSeek-V3 `68.6 KiB/tok` 与 Qwen3.8-27B 全局层 `64 KiB/tok`」**：由公开配置计算，未从实机 `nvidia-smi` 实测。
5. **「DeepSeek-V4 单条 1M 序列约 `7 GB`」**：由报告中 `V4-Pro` KV 为 `V3.2` 的 `10%` 反推，未计索引器缓存。
6. **「`200K` 续轮首字约 `250 ms`」与「全交换约 `2.40 ms`」**：按标称带宽粗估，需在目标集群用 HiCache / DeepEP 实测。
7. **线性层状态体积口径**：`144 MiB` 与 `414 MiB` 按 FP32 每头 `128 × 128` 核算，实际实现可能采用 BF16 或含卷积缓存。

#### 修订记录

| 日期 | 改了什么 |
|---|---|
| `2026-11-18` | 删除未核实规格、按官方配置复算 Kimi K3 与 V4.1-Flash、两段代码改贴真实输出、新增诚实清单。 |
| `2026-12-12` | 补充 MiniMax-M4（arXiv:2612.11484）的 MSA2（`17.0 KiB/tok`、`4 KiB` 块与 MFlashKV）及多模态分离 MoE 前沿说明。 |
| `2026-12-19` | 清理模板化过渡块与冗余标签。 |

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Shazeer et al. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR / arXiv:1701.06538 (2017). [arxiv.org/abs/1701.06538](https://arxiv.org/abs/1701.06538)

[2] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024). [arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[3] Qwen Team. Qwen3.8-27B model configuration (config.json). Hugging Face (2026). [huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

[4] Kimi Team. Kimi K2: Open Agentic Intelligence. arXiv:2507.20534 (2025). [arxiv.org/abs/2507.20534](https://arxiv.org/abs/2507.20534)

[5] DeepSeek-AI. DeepEP: an efficient expert-parallel communication library. GitHub (2025). [github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)

[6] DeepSeek-AI. EPLB: Expert Parallelism Load Balancer. GitHub (2025). [github.com/deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB)

[7] SGLang Project. dp_attention.py (data-parallel attention). GitHub (2025). [github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/dp_attention.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/dp_attention.py)

[8] Kimi Team. Kimi K3: Open Frontier Intelligence. arXiv:2607.24653 (2026). [arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

[9] SGLang Project. HiCache design document. GitHub (2025). [github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)

[10] Qin et al. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. USENIX FAST / arXiv:2407.00079 (2025). [arxiv.org/abs/2407.00079](https://arxiv.org/abs/2407.00079)

[11] Qwen Team. Qwen3.8-Flash technical report. GitHub (2026). [github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)

[12] NVIDIA. NVIDIA H100 Tensor Core GPU datasheet. NVIDIA. [resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)

[13] DeepSeek-AI. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. arXiv:2405.04434 (2024). [arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)

[14] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388 (2025). [arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

[15] Liu, Zaharia, and Abbeel. Ring Attention with Blockwise Transformers for Near-Infinite Context. ICLR / arXiv:2310.01889 (2024). [arxiv.org/abs/2310.01889](https://arxiv.org/abs/2310.01889)

[16] Brandon et al. Striped Attention: Faster Ring Attention for Causal Transformers. arXiv:2311.09431 (2023). [arxiv.org/abs/2311.09431](https://arxiv.org/abs/2311.09431)

[17] Moonshot AI. Kimi-K3 model configuration (config.json), Hugging Face, accessed 2026-11-18. [huggingface.co/moonshotai/Kimi-K3/blob/main/config.json](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)

[18] DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. arXiv:2606.19348 (2026). [arxiv.org/abs/2606.19348](https://arxiv.org/abs/2606.19348)

[19] Kimi Team. Kimi Linear: An Expressive, Efficient Attention Architecture. arXiv:2510.26692 (2025). [arxiv.org/abs/2510.26692](https://arxiv.org/abs/2510.26692)

[20] DeepSeek-AI. DeepSeek-V4.1-Flash model configuration (config.json), Hugging Face, accessed 2026-11-18. [huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)

[21] MiniMax Team. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. arXiv:2612.11484 (2026). [arxiv.org/abs/2612.11484](https://arxiv.org/abs/2612.11484)

---

本章代码：[`24-long-context-moe/`](../24-long-context-moe/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/24-long-context-moe.ipynb) · 上一章：[ZTL-23｜系统｜把模型部署成服务](./23-serving.md) · [目录](./README.md) · 下一章：[ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md)
