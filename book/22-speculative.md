# ZTL-22｜系统｜让草稿减少解码开销

> **核心命题**：投机解码是用低并发下空转的 Tensor Core 算力去兑换昂贵的 HBM 权重搬运次数。修正拒绝采样在数学上严格锁定目标分布零损等价，净加速比取决于平均接受率 $`\alpha`$ 压倒草稿开销比 $`c`$。草稿器已从独立小模型演进为原生 MTP 头与单步并行块扩散头；在混合线性态架构与高并发场景下，还必须配齐 `ReplaySSM` 状态回滚与动态批度熔断。
>
> **使用方式与先修要求**：本篇位居 L5 推理与服务系统层第四站。阅读前建议先熟悉温度采样与总变差距离（第 02 篇）、Roofline 脊点（第 06 篇），以及分页键值调度（[ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md)）与量化带宽账（[ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md)）。全篇围绕同一条硬指标展开：在不允许任何近似掉点的前提下，把单卡 H100 部署 `Qwen3.8-27B`（下文称案例模型；并对照 `DeepSeek-V3` 与 `Kimi K3`）的单流 TPOT 从 `~18 ms` 压进 `6 ms` 以内，同时守住高峰大并发吞吐不倒退。基准步时（`18.0 ms`）、草稿步时与并验开销为基于 H100 带宽下限设定的建模参数，其余统计分布、状态回滚与屋顶线拐点均由配套脚本实算给出。
>
> **动手实践**：第 2 章提供 35 行修正拒绝采样 10 万次蒙特卡洛核验脚本（实测 `TVD < 0.001`）；第 3 章提供串行草稿步长寻优与块扩散草稿（DFlash2）墙钟加速对账器；第 4 章提供线性状态 `ReplaySSM` 逐比特重放与高并发熔断仿真脚本。

**主线位置**：上一篇 [ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md) 算清了有损数值压缩的四笔账。面对零精度漂移红线与“每吐一词必串行搬一遍权重”的限制，本篇切入严格无损的正交维度：不动主模型数值精度，借轻量草稿与单次并验省去逾七成权重读取。下一篇 [ZTL-23｜系统｜把模型部署成服务](./23-serving.md) 将迈向多节点集群，解决有效吞吐与预填解码分离。

## 导读 · 先给结论

- **低并发并验 9 个位置与单算 1 词耗时几无差异，空转算力免费提供了批改窗口**。单卡 H100（脊点 `295 FLOPs/Byte`）跑案例模型单流解码时逾 `99%` 算力空转，读 1 遍 `54 GB` 权重并验 `M = 9` 槽仅从 `18.0 ms` 微增至 `18.8 ms`；首拒原地修正与全通奖励词确保每轮保底进 1 词、封顶进 $`\gamma + 1`$ 词[[1]](https://arxiv.org/abs/2211.17192)[[2]](https://huggingface.co/Qwen/Qwen3.8-27B)。
- **修正拒绝采样在任意温度随机采样下严格无损，输出边际分布与原模型恒等**。候选词按概率比 $`\min(1, p(x)/q(x))`$ 削峰放行，拒绝时禁止重抽原分布，必须从正残差归一化分布 $`p'(x) \propto \max(0, p(x) - q(x))`$ 补采，两路相加恒等 $`p(x)`$ ，开启 `T = 1.0` 思考模式也毫无偏差[[1]](https://arxiv.org/abs/2211.17192)[[3]](https://arxiv.org/abs/2302.01318)。
- **净加速要求接受率 $`\alpha`$ 压倒开销比 $`c`$，草稿器已从串行 MTP 跨向并行块扩散头**。串行净加速比为 $`S = \mathbb{E}[\tau] / (\gamma c + 1)`$ ，挂重草稿跑高熵任务反会倒亏延迟；`DeepSeek-V3/V4` 内置原生 `MTP` 消除偏移，块扩散草稿（`DFlash2`）更单步并行吐出 8 词，将均接推至 `4.80` 词，获得 `2.7～3.4×` 提速[[4]](https://arxiv.org/abs/2503.01840)[[5]](https://arxiv.org/abs/2412.19437)[[6]](https://inco.ai/blog/dflash2/)。
- **混合线性层被拒草稿会原地污染状态矩阵，需靠 `ReplaySSM` 重放省下 32 倍显存**。主流混合旗舰的线性层每步原地覆写定长状态，无法像追加式 KV 那样简单减游标；`ReplaySSM` 仅存每步约 `1～2 KB` 门控输入，由融合核从锚点重放合法前缀，将窗口内存从 `512 KB` 压至 `16 KB`[[7]](https://vllm.ai/blog/2026-07-27-k3)。
- **高并发大 Batch 会把核验总行数推过硬件脊点，生产集群必须配置动态批度熔断**。并发升至 `B = 48～80` 时，$`B(\gamma + 1)`$ 越过脊点进入算力饱和区，被拒草稿沦为无效算力并拖累吞吐逾四成；配置批度熔断门禁可在低并发享 `5.6 ms` 极速，高峰期自动退回标准解码守住吞吐[[8]](https://arxiv.org/abs/2310.18813)。

![用空转算力兑权重搬运，无损将单流 TPOT 从 18ms 压破 6ms](assets/22-speculative/fig-01.svg)

**与系列其他文档的分工**：温度缩放、截断采样与总变差距离回顾 [ZTL-02｜数学｜条件概率、softmax 与采样](./02-softmax-sampling.md)，算术强度与屋顶线回顾 [ZTL-01｜数学｜符号、向量与矩阵乘法](./01-matmul.md) 与 [ZTL-06｜数学｜一张纸算清算力、显存与缩放](./06-compute-memory-scaling.md)，因果掩码、注意力变体与旋转位置下标见 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md) 与 [ZTL-09｜模型｜让模型知道顺序](./09-position.md)，连续批处理与量化回顾 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md) 与 [ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md)；多实例有效吞吐压测、前缀路由与预填解码分离移交下一篇 [ZTL-23｜系统｜把模型部署成服务](./23-serving.md)。

## 第 1 章 · 空转算力与批改窗口

在单张 H100 SXM5（`80 GiB`）上部署混合稠密旗舰 `Qwen3.8-27B`（64 层、词表 `248,320`，48 层线性注意力 `GDN` 与 16 层全局 `Gated GQA` 按 3:1 交替），集群同时运行多卡 `DeepSeek-V3` 主力节点[[2]](https://huggingface.co/Qwen/Qwen3.8-27B)[[5]](https://arxiv.org/abs/2412.19437)。面对合规审计与强化学习采样管线，业务定下两条硬指标：输出词元分布与原版 BF16 模型**数学上 100% 严格无损**，同时把单流解码 TPOT 从 `~18.0 ms` 压进 `6.0 ms` 以内（破 `166 tok/s`）。

把 `18.0 ms` 无损压进 `6.0 ms`，单靠优化单步内核办不到：案例模型 BF16 权重占约 `54.0 GB`，H100 单向带宽峰值为 `3.35 TB/s`，即便跑满极限带宽且忽略状态访存，每吐 1 词搬一遍权重至少耗费 $`54.0 / 3350 \approx 16.12\text{ ms}`$ ；计入全局 KV、48 层 `GDN` 状态读写与发射开销后，本章建模取 `18.0 ms` 作为标准单步基线[[1]](https://arxiv.org/abs/2211.17192)[[9]](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)。不打破“读一遍权重只产一词”的串行限制就跨不过带宽下限，唯一无损出路是**投机解码**：先由轻量草稿器猜出一串词，再由目标大模型**读一遍权重并行核验**[[10]](https://arxiv.org/abs/1811.03115)[[11]](https://huggingface.co/blog/assisted-generation)。

### 1.1 Roofline 下的 M 行倍增与脊点 295

H100 的 BF16 稠密峰值为 `989 TFLOPS`，除以 `3.35 TB/s` 带宽得计算访存脊点 $`295\text{ FLOPs/Byte}`$ [[1]](https://arxiv.org/abs/2211.17192)[[3]](https://arxiv.org/abs/2302.01318)。线性层单次前向词元行数为 $`M`$ 、参数量为 $`P`$ 时，读一遍 BF16 权重固定搬运 $`2P`$ 字节、乘加 $`2MP`$ 次，算术强度恰为 $`M\text{ FLOPs/Byte}`$ 。单流标准解码 `M = 1` 时算术强度仅 `1 FLOP/Byte`，Tensor Core 算完 `54 GFLOPs` 只需 `0.055 ms`，超过 `99.6%` 的算力在空等显存。

若草稿器给出连续 $`\gamma = 8`$ 个候选词，把锚点词 $`x_t`$ 与草稿拼成长度 `M = 9` 的短块挂上因果掩码一次送入目标模型，`54.0 GB` 权重依然**只从 HBM3 读取 1 遍**，`M = 9` 离脊点 `295` 仍差三十多倍，单次验证耗时仅微增至 `18.8 ms`；同时整块 `9` 个词元依次绑定递增下标 `t, t+1, ..., t+8`，全局注意力的部分旋转位置编码一次性并行施加，结果与逐词递推完全一致[[2]](https://huggingface.co/Qwen/Qwen3.8-27B)。下表对照单流与高峰并发的屋顶线位置：

| 前向核验模式 | 总词元行数 M | 算术强度 AI | 目标前向耗时 | 硬件状态与账面结论 |
|---|---|---|---|---|
| 单流标准解码（`B=1`） | `M = 1` | `~1 FLOP/B` | `18.0 ms` | 重度带宽受限，算力空转逾 99% |
| 短链并验（`B=1, γ=4`） | `M = 5` | `~5 FLOPs/B` | `18.4 ms`（`+2.2%`） | 带宽受限，多获 4 个并行核验位 |
| 整块并验（`B=1, γ=8`） | `M = 9` | `~9 FLOPs/B` | `18.8 ms`（`+4.4%`） | 带宽受限，多获 8 个并行核验位 |
| 高峰常开（`B=80, γ=8`） | `M = 720` | `>295 FLOPs/B` | `118.5 ms`（涨 6 倍） | 越过脊点转算力饱和，投机反亏 |

### 1.2 因果掩码下的修正与奖励词

给定锚点词 $`x_t`$ ，草稿器提议 $`\gamma`$ 个候选词 $`\tilde{x}_1 \dots \tilde{x}_\gamma`$ 并记下分布 $`q_1 \dots q_\gamma`$ ，将长度 $`\gamma + 1`$ 的拼接块一次送入目标模型。借下三角因果掩码，目标模型单次前向并行算出 $`\gamma + 1`$ 个目标分布，再从左向右逐位裁定[[1]](https://arxiv.org/abs/2211.17192)[[11]](https://huggingface.co/blog/assisted-generation)：

- **中途第 $`k`$ 位首拒：原地换词并截断后段**。前 $`k - 1`$ 词合法意味着槽位 $`k`$ 依赖的上文完全真实，$`p_k`$ 百分之百有效；系统丢弃后续失效草稿，当场用 $`p_k`$ 与 $`q_k`$ 补采修正词 $`x'_k`$ ，本轮保底稳进至少 1 词。
- **$`\gamma`$ 个草稿全数过关：额外拿第 $`\gamma + 1`$ 奖励词**。最末槽早已备好合法的 $`p_{\gamma+1}`$ ，直接从中采出 1 个免费奖励词 $`x_{\gamma+1}`$ ，单次前向推进 $`\gamma + 1`$ 词[[1]](https://arxiv.org/abs/2211.17192)[[3]](https://arxiv.org/abs/2302.01318)。

![读 1 次权重并验 9 个位置，吐 5 词耗时从 90.0 ms 压至 27.0 ms](assets/22-speculative/fig-02.svg)

如上图所示，标准 5 步串行解码需读 5 次权重共 `270 GB`（`90 ms`），块投机仅读 1 次权重并验 `M = 9` 行，总耗时压至 `27 ms`。第 $`k`$ 槽拒词换入修正词后，分页 KV 调度器只需将逻辑长度游标回拨至 $`t + k`$ ，在纯注意力层上零字节拷贝。

> **工程陷阱：误以为投机解码省掉了网络层计算、降低了总浮点运算量（FLOPs）**。草稿器自身消耗算力，被拒槽位的大模型乘加也全部作废，因此**总 FLOPs 反而更高**；投机解码赚的是拿低并发空转算力去换昂贵的 HBM 权重搬运次数[[9]](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)。

时间账算清后，下一章解决合规与 RL 采样团队最关心的质疑：开启 `T = 1.0` 随机采样时，先让弱十倍的草稿器抽词，如何保证最终输出分布与原大模型零偏差？

## 第 2 章 · 分布严格无损的数学原理

案例模型开启思考模式时推荐 `T = 1.0, top_p = 0.95, top_k = 20`[[2]](https://huggingface.co/Qwen/Qwen3.8-27B)。只要执行**修正拒绝采样**，输出边际分布就与原大模型**严格恒等、零近似误差**[[1]](https://arxiv.org/abs/2211.17192)[[3]](https://arxiv.org/abs/2302.01318)。

### 2.1 贪心前缀和随机采样的削峰补偿

在贪心解码（`T = 0`）特例下，只需逐位比对草稿词是否等于目标最大概率词，将首个失配槽换为目标冠军词并截断后段即逐字重合[[10]](https://arxiv.org/abs/1811.03115)。在非零温度随机采样（$`T > 0`$ ）下，目标与草稿两侧必须先跑完对称的温度缩放及 `Top-k / Top-p` 截断重归一化，得到同一全词表单纯形上的 $`p(x)`$ 与 $`q(x)`$ [[1]](https://arxiv.org/abs/2211.17192)[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。拒绝后绝不能重抽原分布 $`p(x)`$ ——草稿高估的词（$`q(x) > p(x)`$ ）在接受分支已拿满 $`p(x)`$ 份额，重抽 $`p`$ 会令其被双重加权。无偏三步协议如下[[1]](https://arxiv.org/abs/2211.17192)[[3]](https://arxiv.org/abs/2302.01318)：

1. **草稿提议**：按草稿分布抽样候选词 $`x \sim q(\cdot)`$ ，同时独立抽取 $`u \sim \mathrm{Uniform}(0, 1)`$ 。
2. **概率比削峰接受**：若 $`u \le \min(1, p(x)/q(x))`$ ，当场放行候选词 $`x`$ 。
3. **残差正部补偿重采**：一旦 $`u`$ 超出阈值即拒绝，禁止重抽 $`p`$ ，改为从正残差归一化分布 $`p'(x)`$ 补采替补词：

```math
p'(x) = \frac{\max\bigl(0,\; p(x) - q(x)\bigr)}{\sum_{v \in \mathcal{V}} \max\bigl(0,\; p(v) - q(v)\bigr)}
```

### 2.2 恒等式、手算与蒙特卡洛验证

直接接受分支中，词 $`x`$ 被抽中且过关的概率为 $`\min(p(x), q(x))`$ ；对全词表求和得总接受率 $`\alpha = \sum_v \min(p(v), q(v))`$ ，由概率和为 1 得总拒绝率 $`1 - \alpha`$ [[1]](https://arxiv.org/abs/2211.17192)：

```math
1 - \alpha = \sum_{v \in \mathcal{V}} \max\bigl(0,\; p(v) - q(v)\bigr) = D_{\mathrm{TV}}(p, q)
```

总拒绝率的含义：总拒绝率 $`1 - \alpha`$ 恰等于两分布的总变差距离（见 [ZTL-02｜数学｜条件概率、softmax 与采样](./02-softmax-sampling.md)）。同时它**严格等于残差分布 $`p'(x)`$ 的归一化分母**。两分支合并：合并直接接受与拒绝补采两条互斥分支，$`1 - \alpha`$ 当场约消：

```math
\mathbb{P}(\mathrm{out} = x) = \min\bigl(p(x), q(x)\bigr) + \max\bigl(0,\; p(x) - q(x)\bigr) \equiv p(x)
```

分两类核验恒等号：当 $`p(x) \ge q(x)`$ 时，左端为 $`q(x) + p(x) - q(x) = p(x)`$。当 $`p(x) \lt q(x)`$ 时，左端为 $`p(x) + 0 = p(x)`$。

整块多词并发核验则由条件概率链式法则保证无损。第 1 槽只看真实前缀，分布精确等于 $`p_1`$。只有第 1 词通过核验成为合法样本后，第 2 槽条件分布才会被激活。一旦在第 $`k`$ 槽拒绝，替补词 $`x'_k`$ 补齐了该位的精确条件分布，后方槽位全部丢弃。工程上还需加防下溢保护：当正残差之和趋近零时直接回退按 $`p`$ 抽样，避免除零异常[[6]](https://inco.ai/blog/dflash2/)[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。

![接受分支留住分布重叠底座，残差正部补采一分不差填平目标缺口](assets/22-speculative/fig-03.svg)

对照上方“削峰填谷”分布示意图，这一恒等式的几何意义便跃然纸上。蓝色与橙色柱条的重叠底座 $`\min(p, q)`$ 在首轮抽样中直接放行。草稿高估冒出的橙色尖峰被概率比一刀削平，而削下来的总概率质量 $`1 - \alpha`$，恰好一滴不漏地填入目标分布高出的蓝色洼地 $`\max(0, p - q)`$。

我们用三词表 `{A, B, C}` 手算验算。设目标分布为 `p = (0.50, 0.40, 0.10)`，草稿给出 `q = (0.30, 0.20, 0.50)`。词 A 与 B 抽中即过，贡献 `0.30` 与 `0.20`。高估词 C 接受率削峰至 `0.20`，仅留 `0.10`，总接受率 $`\alpha = 0.60`$。

其余 `0.40` 拒绝流量进入正残差 `(0.20, 0.20, 0.00)`。归一化得 `p' = (0.50, 0.50, 0.00)`，词 C 替补概率归零。乘拒绝率 `0.40` 后向 A 与 B 各补 `0.20`，相加恰为 `(0.50, 0.40, 0.10) = p`。下方脚本执行 10 万次蒙特卡洛核验，实测 `TVD` 收敛至 `0.0009`：

*修正拒绝采样 10 万次蒙特卡洛随机模拟核验*

```python
import random

def speculative_sample_one(p: list[float], q: list[float], rng: random.Random):
    # 1. 草稿提议: 按截断归一化后的草稿分布 q(x) 抽取候选词 x
    u_q, cdf, x = rng.random(), 0.0, len(q) - 1
    for i, qi in enumerate(q):
        cdf += qi
        if u_q < cdf:
            x = i
            break
    # 2. 概率比削峰: 以 min(1, p(x)/q(x)) 概率直接放行候选词
    if rng.random() < min(1.0, p[x] / max(q[x], 1e-12)):
        return x, True
    # 3. 残差正部补偿: 拒绝时严格从 max(0, p - q) 归一化分布补采 (绝不重抽 p!)
    pos_diff = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
    z = sum(pos_diff)
    if z <= 1e-12:  # 浮点下溢工程兜底: 两分布完全重合时安全回退
        return x, False
    u_r, cdf = rng.random() * z, 0.0
    for i, di in enumerate(pos_diff):
        cdf += di
        if u_r < cdf:
            return i, False
    return len(p) - 1, False

p, q = [0.50, 0.40, 0.10], [0.30, 0.20, 0.50]
alpha_theory = sum(min(pi, qi) for pi, qi in zip(p, q))
print(f"目标分布 p={p}, 草稿分布 q={q}")
print(f"理论接受率 α={alpha_theory:.4f}")
rng, N, counts, acc = random.Random(42), 100_000, [0, 0, 0], 0
for _ in range(N):
    tok, ok = speculative_sample_one(p, q, rng)
    counts[tok] += 1
    acc += int(ok)
emp_p = [c / N for c in counts]
tvd = 0.5 * sum(abs(ep - pi) for ep, pi in zip(emp_p, p))
print(f"实测接受率={acc/N:.4f} | 实测分布={[round(v,4) for v in emp_p]}, TVD={tvd:.4f}")
```

*输出*

```text
目标分布 p=[0.5, 0.4, 0.1], 草稿分布 q=[0.3, 0.2, 0.5]
理论接受率 α=0.6000
实测接受率=0.5987 | 实测分布=[0.4991, 0.4002, 0.1007], TVD=0.0009
```

线上 C++ 与 Triton 采样算子有两处边界防御：`max(q[x], 1e-12)` 防止半精度归一化下溢触发除零；当草稿预测极准使残差总和 `z` 趋近于零时直接返回原候选词，避免归一化产生 `NaN`。十万次蒙特卡洛实测接受率 `0.5987` 落在理论值 `0.6000` 的标准误之内，`TVD = 0.0009` 印证分布严格收敛于原模型。

> **工程陷阱：两侧 `Top-k / Top-p` 截断不对称，或子集选择器漏做“回投全词表”记账**。概率比与正残差要求两侧统一在全词表口径下归一化；截断不对称或未回投会导致数理长链掉点约 `1.5%`。必须对两侧施加对称截断函数，并将子集分布按索引还原回全词表再求残差[[6]](https://inco.ai/blog/dflash2/)[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。

分布无损已经证透，但不同草稿器在墙钟时间上表现悬殊：为何代码场景挂轻量草稿能提速逾三倍，而挂 7B 草稿跑创意写作反而变慢？下一章推导净加速比的盈亏边界。

## 第 3 章 · 净加速比的盈亏平衡点

目标验证虽是并行的，传统草稿器逐词猜词却串行卡在主链路上消耗毫秒数[[1]](https://arxiv.org/abs/2211.17192)[[13]](https://arxiv.org/abs/2310.07177)。本章顺着加速比公式算清盈亏边界，并梳理草稿器的四代演进。

### 3.1 期望步长与 α 大于 c 的平衡条件

设每轮提议 $`\gamma`$ 个草稿词、条件接受率均值为 $`\alpha \in [0, 1)`$ ，记单轮实际产出词数为 $`\tau`$ 。“至少产出 $`k`$ 词”等价于前 $`k - 1`$ 个草稿连续过关（概率 $`\alpha^{k-1}`$ ），有限等比求和给出**单轮期望接受长度**[[1]](https://arxiv.org/abs/2211.17192)：

```math
\mathbb{E}[\tau] = \sum_{k=1}^{\gamma + 1} \alpha^{k - 1} = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}
```

接着核算墙钟时间分母。记目标单步耗时为 $`t_{\mathrm{tgt}}`$，串行草稿单步耗时为 $`t_{\mathrm{drf}}`$，定义**草稿开销比** $`c = t_{\mathrm{drf}} / t_{\mathrm{tgt}}`$。低并发并验耗时比约为 `1`（本篇假设取 1.04）。串行连猜 $`\gamma`$ 步加 1 次并验共耗 $`(\gamma c + 1)t_{\mathrm{tgt}}`$，作比即得**串行草稿净加速比**[[1]](https://arxiv.org/abs/2211.17192)[[11]](https://huggingface.co/blog/assisted-generation)：

```math
S_{\mathrm{serial}}(\alpha, \gamma, c) = \frac{\mathbb{E}[\tau]}{\gamma c + 1} = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}
```

取 $`\gamma = 1`$ 并令加速比大于 `1`，盈亏边界即出现：**平均接受率必须超过草稿开销比，即 $`\alpha > c`$** 。`7B` 重草稿开销比达 $`c = 0.26`$ ，设 $`\gamma = 4`$ 时分母涨至 `2.08`，高温写作下 $`\alpha = 0.44`$ （$`\mathbb{E}[\tau] = 1.76`$ ），净加速比跌至 `0.846×`，反慢逾 `15%`。分子边际增量 $`\alpha^\gamma`$ 指数衰减而分母 $`\gamma c`$ 线性累加，因此串行草稿存在唯一最优点 $`\gamma^*`$ ；即便 $`\alpha`$ 升至 `0.80+`，连猜 7 步的 `7c` 耗时仍会吃掉近四成提速空间[[11]](https://huggingface.co/blog/assisted-generation)[[14]](https://arxiv.org/abs/2406.16858)[[15]](https://arxiv.org/abs/2602.06036)。

### 3.2 草稿器四代演进与单步块扩散

围绕推高接受率 $`\alpha`$ 与压缩耗时分母，草稿器走过四代迭代：

- **第一代：独立同词表小模型**[[1]](https://arxiv.org/abs/2211.17192)[[11]](https://huggingface.co/blog/assisted-generation)。免训练但强绑同词表（如混合旗舰的新词表无法混挂旧词表小模[[2]](https://huggingface.co/Qwen/Qwen3.8-27B)），双份权重与多卡通信使 `c` 难以下探 `0.12`。
- **第二代：零参数 Prompt N-gram 与前瞻解码**[[16]](https://arxiv.org/abs/2402.02057)。回扫提示词做后缀匹配，零显存且 `c < 0.01`，在代码改写与原文摘录中可提速 2～3 倍，全新长链推演时命中率偏低。
- **第三代：特征自回归 EAGLE-3 与原生 MTP 头**[[4]](https://arxiv.org/abs/2503.01840)[[5]](https://arxiv.org/abs/2412.19437)[[14]](https://arxiv.org/abs/2406.16858)[[17]](https://arxiv.org/abs/2401.10774)[[18]](https://arxiv.org/abs/2305.09781)[[19]](https://arxiv.org/abs/2404.19737)。从 `Medusa`、树掩码 `SpecInfer` 到 `EAGLE-2/3`，`c` 压入 `0.04`；主流旗舰更内置原生 `MTP` 头[[2]](https://huggingface.co/Qwen/Qwen3.8-27B)[[5]](https://arxiv.org/abs/2412.19437)，均接达 `4.28` 词，但串行 7 步仍使 TPOT 停在 `7.08 ms`。
- **第四代：块扩散单步并行草稿（`DFlash2`）**[[6]](https://inco.ai/blog/dflash2/)[[15]](https://arxiv.org/abs/2602.06036)。抽取案例模型第 `[1, 16, 31, 46, 61]` 五层隐状态作条件，喂入全掩码块 `[锚点 | mask × 7]`，**仅跑 1 次并行前向就生成整块 8 词**，将加速比分母从线性累加的 $`\gamma c + v_{\mathrm{ratio}}`$ 改为常数级的 $`c_{\mathrm{blk}} + v_{\mathrm{ratio}}`$ 。在此基础上叠加 `+2.0M` 参数的双线性路径选择器（针对 `Top-16` 覆盖 `99.5%` 的候选集消除相邻重复）与 `+16.5M` 参数的双抽头动态卷积（将 `MATH-500` 块尾接受率稳在 `86%` 以上），仅增 `1.3%` 循环耗时即把案例模型（`block = 8`）均接推至 `4.80` 词、TPOT 压至 `5.62 ms`（提速 `2.7～3.4×`）。同期 `Kimi K3` 配并行草稿 `DSpark` 在 GB300 上也跑出 `4.73` 词与 `3.14×` 提速[[6]](https://inco.ai/blog/dflash2/)[[7]](https://vllm.ai/blog/2026-07-27-k3)。

![块扩散草稿 把串行猜词压成单步块扩散，Qwen3.8-27B 净提速突破 3.2 倍](assets/22-speculative/fig-04.svg)

上图对比五种方案的净加速比：案例模型配 `DFlash2` 达 `3.20×`，`Kimi K3` 配 `DSpark` 达 `3.14×`（`118 -> 370 tok/s`），而高温写作配重草稿因接受率低（`α = 0.44`）反跌至 `0.84×`（TPOT `21.3 ms`）。下面用 Python 脚本定量对比串行步长寻优与块扩散的墙钟账单：

*串行步长寻优与 MTP 对块扩散草稿（DFlash2）的 TPOT 对账*

```python
T_BASE_MS = 18.0

def expected_tokens(alpha: float, gamma: int) -> float:
    return float(gamma + 1) if alpha > 0.9999 else (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)

def serial_speedup(alpha: float, gamma: int, c: float, v_ratio: float = 1.04) -> float:
    return 1.0 if gamma == 0 else expected_tokens(alpha, gamma) / (gamma * c + v_ratio)

def solve_best_serial(alpha: float, c: float, max_g: int = 12) -> tuple:
    return max(((g, serial_speedup(alpha, g, c)) for g in range(0, max_g + 1)), key=lambda x: x[1])

for name, a, c, g in [("高温写作+7B重草稿", 0.44, 0.26, 4), ("通用对话+小草稿", 0.70, 0.14, 4), ("代码生成+EAGLE-3", 0.83, 0.04, 6)]:
    et, sf = expected_tokens(a, g), serial_speedup(a, g, c)
    gs, ss = solve_best_serial(a, c)
    print(f"{name:15s} | g={g}: E[t]={et:.2f}, S={sf:.2f}x (TPOT={T_BASE_MS/sf:5.2f}ms) | 最优 g*={gs:2d}->S*={ss:.2f}x")

tpot_mtp = (7 * 1.65 + 18.75) / 4.28
tpot_df2 = (1 * 8.20 + 18.80) / 4.80
print(f"原生串行 MTP (E[t]=4.28): TPOT={tpot_mtp:.2f}ms ({T_BASE_MS/tpot_mtp:.2f}x) | 并行块扩散 块扩散草稿 (E[t]=4.80): TPOT={tpot_df2:.2f}ms ({T_BASE_MS/tpot_df2:.2f}x)")
```

*输出*

```text
高温写作+7B重草稿      | g=4: E[t]=1.76, S=0.84x (TPOT=21.32ms) | 最优 g*= 1->S*=1.11x
通用对话+小草稿        | g=4: E[t]=2.77, S=1.73x (TPOT=10.39ms) | 最优 g*= 3->S*=1.73x
代码生成+EAGLE-3    | g=6: E[t]=4.29, S=3.35x (TPOT= 5.38ms) | 最优 g*=10->S*=3.56x
原生串行 MTP (E[t]=4.28): TPOT=7.08ms (2.54x) | 并行块扩散 块扩散草稿 (E[t]=4.80): TPOT=5.62ms (3.20x)
```

前三行展示了 $`\alpha`$ 与 $`c`$ 的博弈：`7B` 重草稿遇上高温写作固定 `g = 4` 时单词耗时恶化至 `21.32 ms`（全局最优仅 `g* = 1`）；轻量 `EAGLE-3` 在低熵代码生成中则可把步长拉至 `g* = 10`。最末行对比案例模型思考模式：原生 `MTP` 串行 7 步累计 `11.55 ms`，使 TPOT 卡在 `7.08 ms`；换用单步并行块扩散草稿（`DFlash2`）后草稿耗时缩至 `8.20 ms`，配合 `4.80` 词均接，TPOT 压至 `5.62 ms`（净提速 `3.20×`）。四代草稿器选型边界如下（遇垂类漂移可配合异步在线蒸馏热更新[[13]](https://arxiv.org/abs/2310.07177)）：

| 草稿器代际 | 草稿耗时与显存账 | 核心特征与依赖机制 | 典型接受长度与提速 | 工业代表与选型 |
|---|---|---|---|---|
| ① 独立小模型 | 串行 $`\gamma c`$ （`c≈0.14+`）；双份权重与 KV | 从词元重算；强绑同词表且 TP 难对齐 | `2.5～3.1` 词；`1.5～1.9×` | 仅限现成同词表小模快速验证 |
| ② Prompt N-gram | `c < 0.01`；零额外显存 | 后缀哈希直接摘取上文重复片段 | 高复现 `3.5+` 词；`2.2～3.5×` | 代码重构、RAG 原文摘录首选 |
| ③ EAGLE-3 / 原生 MTP | 串行 $`\gamma c`$ （`c≈0.04～0.09`）；单层共享头 | 复用主干隐状态；预训练同源零偏移 | 案例模型 MTP `4.28` 词；`2.2～2.8×` | `DeepSeek-V3/V4`、案例模型开箱标配 |
| ④ 块扩散（DFlash2） | 单步并行 $`c_{\mathrm{blk}}`$ ；5 层轻量头 | 抽 5 层隐状态 + 动态卷积 + 双线性路径选择 | 案例模型 `4.80` 词；`2.7～3.4×` | `Qwen3.8-27B` 极低时延主力 |

> **工程陷阱：看到报告写“平均接受长度 `4.80` 词”，就直接承诺端到端墙钟提速 `4.80` 倍**。漏算分母里的草稿块前向开销与并验微增项，`4.80 / 1.50 = 3.20×` 才是真实净加速比。评审时必须同时汇报**期望接受词数**与**实测 TPOT（ms/tok）**[[6]](https://inco.ai/blog/dflash2/)。

单流 `5.62 ms` 跑通后，推上生产集群还剩两道系统关：混合线性注意力层被拒草稿原地污染了定长状态矩阵该如何回退？高峰并发升至 `B = 48` 以上为何全站吞吐反而下跌？下一章逐一解决。

## 第 4 章 · 线性状态回滚与批量并发的动态调整

把投机解码推进混合架构与多租户集群，必须处理**混合线性态的原地覆写回退**与**高峰大并发越过脊点的算力饱和反转**[[7]](https://vllm.ai/blog/2026-07-27-k3)[[8]](https://arxiv.org/abs/2310.18813)[[20]](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)。

### 4.1 定长状态的原地覆写与 ReplaySSM 重放

纯全局注意力模型（如全 GQA 或全 MLA）的 KV 缓存只追加不修改，拒绝末尾 4 词只需把块表游标减 4，零数据拷贝[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。而 `Qwen3.8-27B`（48 层 `GDN`）与 `Kimi K3`（69 层 `KDA`）超四分之三的层采用**定长状态原地覆写**的线性递推[[2]](https://huggingface.co/Qwen/Qwen3.8-27B)[[7]](https://vllm.ai/blog/2026-07-27-k3)[[21]](https://arxiv.org/abs/2510.26692)：

```math
S_t = \bigl(I - \beta_t k_t k_t^\top\bigr)\,\mathrm{Diag}(\alpha_t)\, S_{t-1} + \beta_t k_t v_t^\top
```

验证核扫过整块候选词后，末尾被拒的错误草稿已原地污染了 $`S_{t+\gamma}`$ ；当 $`\beta_t \to 1`$ 时投影阵奇异不可逆，而每步保存全矩阵快照（8 步占 `512 KB/头`）又会额外耗尽数十 GB 显存[[7]](https://vllm.ai/blog/2026-07-27-k3)[[20]](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)。

`Kimi K3` 联合 vLLM 与 SGLang 的方案是 **`ReplaySSM`**：每轮起点仅锁定 1 份锚点状态 $`S_t`$ ，并验前向时顺手记下每步紧凑门控向量 $`(v_i, k_i, \alpha_i, \beta_i)`$ （每步仅约 `1.5～2.0 KB`，8 步缓冲封顶 `16 KB/头`，较 `512 KB/头` 压缩 `32` 倍）；待核验裁定接受前 $`m`$ 步后，由融合折叠内核从 $`S_t`$ 出发重演前 $`m`$ 步合法向量，结果与逐词解码逐比特一致。配合 SGLang 双向生长统一内存池与 vLLM 定制元数据核（发射开销从 `870 μs` 压至 `34 μs`），两类回退机制对比如下[[7]](https://vllm.ai/blog/2026-07-27-k3)[[20]](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)：

| 状态管理维度 | 全局注意力 KV（GQA / MLA） | 线性状态朴素全快照 | 线性状态 `ReplaySSM` 重放 |
|---|---|---|---|
| 对应架构层 | 案例模型 16 层 GQA / `Kimi K3` 24 层 MLA | 48 层 `GDN` / 69 层 `KDA` 朴素方案 | 48 层 `GDN` / 69 层 `KDA` 生产定案 |
| 更新与污染形态 | 追加写入尾块，历史槽位永不覆写 | 原地覆写定长矩阵，每步拷贝全阵 | 锁定起点锚点 $`S_t`$ ，仅记每步 1～2 KB 输入 |
| 被拒回退开销 | 块表长度游标减 $`\gamma - m`$ （零拷贝） | `512 KB/头` 窗口显存与高带宽写放大 | 融合折叠核重放 $`m`$ 步，省 `32×` 显存 |

### 4.2 高并发下的算力饱和与动态熔断

单张 80 GiB H100 可并跑 `B = 80` 条 4K 请求；并发升至 `B = 48` 与 `B = 80` 时，常开 `block = 8` 把核验总行数推至 `432` 与 `720`（远超脊点 `295`），GPU 进入算力饱和区[[8]](https://arxiv.org/abs/2310.18813)。开放对话下均接约 `3.25` 词，每条请求有 `5.75` 个被拒槽位白耗满载算力，下方脚本实算显示 `B = 48` 吞吐已跌 `13%`，`B = 80` 更从 `3,529 tok/s` 跌至 `2,041 tok/s`（下跌 `42.2%`）。

线上必须配置**动态批度熔断门禁**（`--speculative-disable-by-batch-size 32`）[[8]](https://arxiv.org/abs/2310.18813)[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)：`B ≤ 32` 时全开 `DFlash2 + ReplaySSM` 享低延迟，`B > 32` 则当拍退回标准解码守住峰值吞吐，过渡区间配合阶梯缩块平滑切换；前缀缓存按固定步长留存锚点检查点对齐首轮 $`S_t`$ [[7]](https://vllm.ai/blog/2026-07-27-k3)[[20]](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)。

![ReplaySSM 省 32 倍回滚显存，动态批熔断守住高并发算力顶棚](assets/22-speculative/fig-05.svg)

如上图所示，左半幅 `ReplaySSM` 绕过被拒污染态直接从锚点折叠合法前缀；右半幅在 `B = 32`（`M = 288`）拐点触发动态熔断，贴着吞吐上包络线运行。下方脚本复核两项实算（多机通信抖动未计入）：

*ReplaySSM 逐比特精确回滚与动态批度熔断*

```python
import numpy as np

rng = np.random.default_rng(7)
d, S_anchor = 128, rng.standard_normal((128, 128)).astype(np.float32) * 0.1

def dplr_step(S: np.ndarray, v: np.ndarray, k: np.ndarray, alpha: np.ndarray, beta: float) -> np.ndarray:
    S1 = alpha[:, None] * S
    k_proj = np.sum(k[:, None] * S1, axis=0)
    return S1 - beta * (k[:, None] * k_proj[None, :]) + beta * (k[:, None] * v[None, :])

inputs, S_corrupt = [], S_anchor.copy()
for step in range(7):
    k = rng.standard_normal(d).astype(np.float32)
    k /= np.linalg.norm(k)
    v, alpha, beta = rng.standard_normal(d).astype(np.float32) * 0.2, rng.uniform(0.88, 0.99, d).astype(np.float32), float(rng.uniform(0.3, 0.85))
    inputs.append((v, k, alpha, beta))
    S_corrupt = dplr_step(S_corrupt, v, k, alpha, beta)
    if step == 3:
        S_gold = S_corrupt.copy()

S_replay = S_anchor.copy()
for v, k, alpha, beta in inputs[:4]:
    S_replay = dplr_step(S_replay, v, k, alpha, beta)
print(f"原地污染偏差={np.linalg.norm(S_corrupt - S_gold):.4f} | ReplaySSM最大误差={np.max(np.abs(S_replay - S_gold)):.2e} | 窗口内存:512KB->16KB (省32x)")

W_GB, KV_GB, BW, CMP = 54.0, 0.18, 3.08, 390.0
def eval_serving(b: int, mode: str) -> tuple:
    mode = ("dflash2" if b <= 32 else "std") if mode == "cutoff" else mode
    if mode == "std":
        tpot = max((W_GB + b * KV_GB) / BW, (54.0 * b) / CMP) + 0.46
    else:
        et = 4.80 if b == 1 else 3.25
        t_ver = max((W_GB + b * KV_GB * 1.15) / BW, (54.0 * b * 9) / CMP) + 0.78 + 0.14 * b
        t_drf = max(8.15, (3.8 + 0.03 * b) / BW + (7.6 * b * 8) / CMP + 1.25)
        tpot = (t_drf + t_ver) / et
    return tpot, b * 1000.0 / tpot

for b in (1, 16, 32, 48, 80):
    t0, s0 = eval_serving(b, "std")
    t1, s1 = eval_serving(b, "dflash2")
    tc, sc = eval_serving(b, "cutoff")
    print(f"B={b:2d} | 标准:{t0:5.2f}ms({s0:4.0f}t/s) | 常开投机:{t1:5.2f}ms({s1:4.0f}t/s) | B<=32熔断:{tc:5.2f}ms({sc:4.0f}t/s)")
```

*输出*

```text
原地污染偏差=2.8538 | ReplaySSM最大误差=0.00e+00 | 窗口内存:512KB->16KB (省32x)
B= 1 | 标准:18.05ms(  55t/s) | 常开投机: 5.56ms( 180t/s) | B<=32熔断: 5.56ms( 180t/s)
B=16 | 标准:18.93ms( 845t/s) | 常开投机: 9.57ms(1672t/s) | B<=32熔断: 9.57ms(1672t/s)
B=32 | 标准:19.86ms(1611t/s) | 常开投机:16.40ms(1952t/s) | B<=32熔断:16.40ms(1952t/s)
B=48 | 标准:20.80ms(2308t/s) | 常开投机:23.92ms(2006t/s) | B<=32熔断:20.80ms(2308t/s)
B=80 | 标准:22.67ms(3529t/s) | 常开投机:39.20ms(2041t/s) | B<=32熔断:22.67ms(3529t/s)
```

上半段验证了 `ReplaySSM` 的确定性回滚：7 步草稿全刷进 `S_corrupt` 而仅采纳前 4 步时，末尾 3 个废词造成状态范数偏移 `2.8538`；从锚点 `S_anchor` 顺序重演 `inputs[:4]` 后，最大误差严格为 `0.00e+00`。下半段 `eval_serving` 复现了屋顶线翻转：`B = 1～32` 时显存带宽主导，投机解码把吞吐从 `55～1,611 tok/s` 拉升至 `180～1,952 tok/s`；越过 `B = 32` 后算力接管瓶颈，动态熔断切回 `std` 分支，在 `B = 80` 挽回了 `1,488 tok/s` 高峰吞吐。

> **工程陷阱：给混合架构套用旧版纯 Transformer 投机回退逻辑，只减 KV 游标而漏管线性状态**。首轮拒绝后模型不报错，但全局层已退回正确位置而 `GDN/KDA` 仍残留被拒草稿污染，导致后续数理掉点超 `20%`。必须使用集成双状态池与 `ReplaySSM` 折叠核的新版引擎[[7]](https://vllm.ai/blog/2026-07-27-k3)[[20]](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)。

## 第 5 章 · 投机解码加速总账、核对清单与自测

本章归档单卡 H100 部署案例模型从标准基线 `V0` 到投产定案 `V3` 的四笔账、8 项上线清单与 5 道定量自测题[[6]](https://inco.ai/blog/dflash2/)[[7]](https://vllm.ai/blog/2026-07-27-k3)[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。

### 5.1 四笔账演进定案总表与核对清单

主流推理引擎均已集成并行块投机管线：部署案例模型时，SGLang 可传入 `--speculative-algorithm DFLASH --speculative-num-draft-tokens 8`，vLLM 可配置 `dflash` 并绑定 `--speculative-disable-by-batch-size 32`；底座为 `DeepSeek-V3` 时切为 `deepseek_mtp` 即可[[5]](https://arxiv.org/abs/2412.19437)[[6]](https://inco.ai/blog/dflash2/)[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。

下图与下表归档了基于第 3、4 章建模脚本折算的四阶账单（跨机 RDMA 尾抖动未计入，灰度期需按并发分桶实采 P99 TPOT 曲线）。务必警惕中间态 `V2`（常开无熔断）：实验室 `B = 1` 虽达 `5.62 ms`，早高峰冲上 `B = 80` 时吞吐即跌四成；唯有升级为配齐 `ReplaySSM` 与 `B > 32` 熔断的 `V3`，才能兼顾谷时 `5.62 ms` 与峰时 `3,529 tok/s`：

![三大旗舰配齐并行草稿与状态回滚，单流提速逾 3 倍且高峰吞吐零损](assets/22-speculative/fig-06.svg)

上图按第 3 章脚本建模步时（标准 `18.0 ms`、并验 `18.80 ms`、块草稿 `8.20 ms`）拆解 100 词墙钟耗时：标准解码读 100 次权重耗 `1,800 ms`；`DFlash2` 均接 `4.80` 词只需 `20.8` 轮（验证约 `392 ms` + 草稿约 `171 ms` = `563 ms`，TPOT `5.62 ms`，提速 `3.20×`）。同期 `DeepSeek-V3` 报告第二词接受率 `85%～90%`、原生 MTP 使解码 TPS 提升约 `1.8×`[[5]](https://arxiv.org/abs/2412.19437)；`Kimi K3` 代码均接 `4.73` 词、创意写作 `2.61` 词，同样配 `ReplaySSM`。

| 四笔账核验维度 | V0 标准自回归（`γ=0`） | V1 原生串行 MTP | V2 DFlash2 常开无熔断 | V3 投产定案（ReplaySSM + 熔断） |
|---|---|---|---|---|
| 效果账（`T=1.0` 思考） | `MATH / 代码` 满血基准 | 严格无损（`TVD < 0.001`） | 若漏回滚线性态则掉点崩溃 | `ReplaySSM` 逐比特无损等价 |
| 时延账（`B=1` 单流） | `18.05 ms`（`55 tok/s`） | `7.08 ms`（均接 `4.28` 词） | `5.62 ms`（高峰飙至 `39.2 ms`） | 单流 `5.62 ms`（破 `6 ms`，`3.20×`） |
| 显存与状态账 | 权重 `54.0 GB`，零草稿池 | 共享词表，增量 `< 1.8 GB` | 若存全快照需 `512 KB/头` | 草稿 `3.8 GB`；窗口 `16 KB/头`（省 `32×`） |
| 吞吐与成本账（`B=80`） | 高峰 `3,529 tok/s` | 串行 7 步致高峰倒退 | 过脊点跌至 `2,041 tok/s`（`-42%`） | `B > 32` 熔断稳守 `3,529 tok/s` |

> **上线核对清单：生产集群启用投机解码前必查 8 项**
>
> - **HBM 物理下限先算清**。用权重字节除以带宽算出单步地板，确认瓶颈确属低并发带宽受限[[1]](https://arxiv.org/abs/2211.17192)。
> - **分词器与对称截断闭环**。两侧共享一致词表与截断，启用子集选择器时映射回全词表再求残差[[6]](https://inco.ai/blog/dflash2/)[[12]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。
> - **残差补采与下溢兜底**。拒绝分支严守正残差抽样并带零分母回退，通过十万次蒙特卡洛单测[[3]](https://arxiv.org/abs/2302.01318)。
> - **严守 $`\alpha > c`$ 与墙钟双读数**。实流回放净加速比超 `1.3×`，不拿接受步长冒充真实提速。
> - **优先原生 MTP 或并行块扩散头**。优先底座内置 `MTP` 或官方并行草稿方案（`DFlash2` / `DSpark`），避开双模型负担[[4]](https://arxiv.org/abs/2503.01840)[[5]](https://arxiv.org/abs/2412.19437)[[6]](https://inco.ai/blog/dflash2/)。
> - **混合线性层必开 `ReplaySSM`**。部署含 `GDN` 或 `KDA` 的架构时启用 `ReplaySSM` 防止污染状态残留[[7]](https://vllm.ai/blog/2026-07-27-k3)[[20]](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)。
> - **高并发过脊点动态熔断锁定**。压测设定 `--speculative-disable-by-batch-size`，防高峰吞吐倒退[[8]](https://arxiv.org/abs/2310.18813)。
> - **分布漂移监控与热蒸馏**。同步采集平均接受长度与分桶 TPOT，遇下跌触发异步在线蒸馏[[13]](https://arxiv.org/abs/2310.07177)。

### 5.2 自测题与参考解析

**自测题 1（修正拒绝采样手算）**。词表 `{X, Y}` 上目标分布为 `p = (0.75, 0.25)`，草稿分布为 `q = (0.25, 0.75)`。求总接受率 $`\alpha`$ 与替补分布 $`p'`$ ，并核验输出 X 的边际概率确为 `0.75`。

**参考解析**：总接受率 $`\alpha = 0.25 + 0.25 = 0.50`$ ，总拒绝率 `0.50`；正残差 `(0.50, 0.00)` 归一化得 `p' = (1.00, 0.00)`；X 直接通过 `0.25` 加拒绝补采 `0.50` 等于 `0.75`，严格无损。

**自测题 2（MTP 与块扩散草稿墙钟对账）**。`Qwen3.8-27B` 标准步耗 `18.0 ms`，并验耗 `18.8 ms`。甲串行跑 7 步 `MTP`（每步 `1.65 ms`，均产 `4.28` 词）；乙跑 1 次并行 `DFlash2`（`8.20 ms`，均产 `4.80` 词）。求两方案 TPOT 与加速比。

**参考解析**：甲单轮耗 `30.35 ms`，`TPOT = 7.09 ms`（提速 `2.54×`）；乙单轮耗 `27.00 ms`，`TPOT = 5.625 ms`（提速 `3.20×`），压进 `6.0 ms` 红线。

**自测题 3（草稿过重临界接受率反推）**。误选开销比 $`c = 0.30`$ 的大模型作串行草稿，设 $`\gamma = 3`$ （并验比取 `1.0`）。要令净加速比大于 `1.0`，接受率 $`\alpha`$ 至少要超过多少？

**参考解析**：分母倍数为 `1.90`，不亏损要求 $`1 + \alpha + \alpha^2 + \alpha^3 > 1.90`$ ，临界值约为 `0.509`，低于 `50.9%` 必变慢。

**自测题 4（全快照 vs ReplaySSM 显存核算）**。`Qwen3.8-27B` 含 `48` 层 `GDN`，每层 `48` 头，单头状态为 `128 × 128` 的 `float32` 矩阵。存满 `8` 步全快照在 `B = 32` 下占多少 GiB？换用 `ReplaySSM` 占多少？

**参考解析**：单头单步占 `64 KiB`，8 步快照占 `0.5 MiB`，乘上 `48 × 48 × 32` 得 `36.00 GiB`；换用 32 倍压缩的 `ReplaySSM`（每头窗口 `16 KiB`）后骤降至 `1.125 GiB`。

**自测题 5（H100 脊点最大并发估算）**。H100 BF16 理论脊点约 `295 FLOPs/Byte`，核验宽度 `K = 9` 与 `K = 16` 分别在并发 `B` 达多少时越过脊点？

**参考解析**：由 $`K \cdot B \ge 295`$ ，`K = 9` 解得 `B ≥ 33`（门禁常留余量取 `24～32`），树状并验 `K = 16` 解得 `B ≥ 19`。

### 5.3 诚实清单与修订记录

**诚实清单：未核实与有时效的说法**

1. **DFlash2 生产部署状态**：研究博客发表于 2026 年 11 月，官方模型卡集成状态需查最新 release notes。
2. **Kimi K3 在 vLLM/SGLang 的线上采用率**：开源 PR 已合入，实际集群稳定性需按预发布环境逐版本灰度验收。
3. **跨机 RDMA 尾抖动对高峰 P99 的影响**：本篇建模未计入多卡通信抖动，部署后须按并发分桶采集 P99 TPOT 曲线。
4. **异步在线蒸馏热更新草稿头**：具体蒸馏目标与灰度策略需按垂类漂移制定。
5. **混合线性层架构细节（GDN / KDA）**：按公开论文与 `config.json` 核算，厂商专有优化细节以官方发布为准。
6. **ReplaySSM 在不同单头激活模式下的显存收益**：第 4 章以 `128 × 128` 单头为例，具体收益需实装验证。

**修订记录**

| 日期 | 修订内容 |
|---|---|
| `2026-11-19` | 精简标题、独立代码块输出、新增事实账与诚实清单。 |
| `2026-12-19` | 统一 `DFlash2` 术语、清理模板化过渡块与冗余标注。 |

### 5.4 接下来的问题在哪

第 19～22 篇已把**单实例推理性能**推到硬件边界。走出单机、把数十台节点部署成 7×24 小时抗洪峰的生产集群时，新问题随即出现：万字长文预填充与 `5.62 ms` 解码同卡争抢算力会触发 P99 SLO 违约，无状态轮询会把多副本前缀缓存打碎。下一篇 [ZTL-23｜系统｜把模型部署成服务](./23-serving.md) 将单机引擎扩展为高可靠、低成本的在线集群服务。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Leviathan Y, Kalman M, Matias Y. Fast Inference from Transformers via Speculative Decoding. ICML 2023 (arXiv:2211.17192) [arxiv.org/abs/2211.17192](https://arxiv.org/abs/2211.17192)

[2] Qwen Team. Qwen3.8-27B Technical Report and Model Card. Hugging Face Qwen/Qwen3.8-27B (2026-08) [huggingface.co/Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)

[3] Chen C, Borgeaud S, Irving G, et al. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318 (2023) [arxiv.org/abs/2302.01318](https://arxiv.org/abs/2302.01318)

[4] Li Y, Zhang H, et al. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv:2503.01840 (2025) [arxiv.org/abs/2503.01840](https://arxiv.org/abs/2503.01840)

[5] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024) [arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[6] Inco AI &amp; z-lab. DFlash 2: Pushing Parallel Speculative Decoding Further with Path Selection and Local Convolutions. Inco AI Technical Blog (2026-08) [inco.ai/blog/dflash2/](https://inco.ai/blog/dflash2/)

[7] vLLM Team &amp; Moonshot AI. vLLM x Kimi K3: Inference at 3-Trillion-Parameter Scale with ReplaySSM and DSpark. vLLM Official Blog (2026-07) [vllm.ai/blog/2026-07-27-k3](https://vllm.ai/blog/2026-07-27-k3)

[8] Su Q, Giannoula C, Pekhimenko G. The Synergy of Speculative Decoding and Batching in Serving Large Language Models. arXiv:2310.18813 (2023) [arxiv.org/abs/2310.18813](https://arxiv.org/abs/2310.18813)

[9] NVIDIA. An Introduction to Speculative Decoding for Reducing Latency in AI Inference. NVIDIA Developer Blog (read 2026-11) [developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)

[10] Stern M, Shazeer N, Uszkoreit J. Blockwise Parallel Decoding for Deep Autoregressive Models. NeurIPS 2018 (arXiv:1811.03115) [arxiv.org/abs/1811.03115](https://arxiv.org/abs/1811.03115)

[11] Gante J. Assisted Generation: a new direction toward low-latency text generation. Hugging Face Blog (2023) [huggingface.co/blog/assisted-generation](https://huggingface.co/blog/assisted-generation)

[12] vLLM Team. Speculative Decoding. vLLM Official Documentation (read 2026-11) [docs.vllm.ai/en/latest/features/speculative_decoding/](https://docs.vllm.ai/en/latest/features/speculative_decoding/)

[13] Liu X, Hu L, Bailis P, et al. Online Speculative Decoding. ICML 2024 (arXiv:2310.07177) [arxiv.org/abs/2310.07177](https://arxiv.org/abs/2310.07177)

[14] Li Y, Wei F, Zhang C, Zhang H. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. EMNLP 2024 (arXiv:2406.16858) [arxiv.org/abs/2406.16858](https://arxiv.org/abs/2406.16858)

[15] Chen J, Liang Y, Liu Z, et al. DFlash: Block Diffusion for Flash Speculative Decoding. arXiv:2602.06036 (2026) [arxiv.org/abs/2602.06036](https://arxiv.org/abs/2602.06036)

[16] Fu Y, Bailis P, Stoica I, Zhang H. Break the Sequential Dependency of LLM Inference Using Lookahead Decoding. ICML 2024 (arXiv:2402.02057) [arxiv.org/abs/2402.02057](https://arxiv.org/abs/2402.02057)

[17] Cai T, Li Y, Geng Z, et al. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. ICML 2024 (arXiv:2401.10774) [arxiv.org/abs/2401.10774](https://arxiv.org/abs/2401.10774)

[18] Miao X, Oliaro G, Zhang Z, et al. SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification. ASPLOS 2024 (arXiv:2305.09781) [arxiv.org/abs/2305.09781](https://arxiv.org/abs/2305.09781)

[19] Gloeckle F, Idrissi B Y, Roziere B, et al. Better &amp; Faster Large Language Models via Multi-token Prediction. ICML 2024 (arXiv:2404.19737) [arxiv.org/abs/2404.19737](https://arxiv.org/abs/2404.19737)

[20] LMSYS Org. SGLang and Miles Add Day-0 Support for Kimi K3. LMSYS Blog (2026-07) [www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)

[21] Kimi Team. Kimi Linear: An Expressive, Efficient Attention Architecture. arXiv:2510.26692 (2025) [arxiv.org/abs/2510.26692](https://arxiv.org/abs/2510.26692)

---

本章代码：[`22-speculative/`](../22-speculative/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/22-speculative.ipynb) · 上一章：[ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md) · [目录](./README.md) · 下一章：[ZTL-23｜系统｜把模型部署成服务](./23-serving.md)
