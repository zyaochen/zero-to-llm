# ZTL-18｜后训练｜多想一会儿是否值得

> **核心命题**：推理期测试时计算必须按难度弹性分档，才能同时守住准确率上限与成本边界。串行长链支持原位反思回溯，并行采样拓宽搜索覆盖，但候选池命中不等于最终选对；准确率随思考长度呈对数饱和，延迟与输出账单却严格线性上涨。
>
> **使用方式与先修要求**：本篇是 L4 后训练与对齐层的收官篇，直接桥接 L5 推理系统层。读者可结合第 02、06、08 篇的采样方差、屋脊线与缓存公式阅读，内容承接 [ZTL-13｜后训练｜奖励、策略梯度与 DPO 的数学](./13-rl-math.md) 与 [ZTL-17｜后训练｜先验证奖励再训练](./17-verifiable-reward.md) 的可验证强化框架。
>
> **实战主线**：全篇围绕建模设定的日均 100 万请求混合工作台展开（65% L1 简单问答抽取、25% L2 常规分析归因、10% L3 代码数理排障，目录单价取输入 `0.50` / 输出 `2.00` 美元每百万词，稳态 `TTFT = 0.14 s`、`TPOT = 8.0 ms`）。按第 4 章配套确定性蒙特卡洛仿真结果，全量放开 16K `xhigh` 思考上限后，全局 P95 首字答案延迟飙至 `48.6 s`、日账单涨至 `4,849.4 美元`（近 5 倍）；弹性分档加早停后压回 `15.5 s`、日费降至 `1,781.0 美元`（净省 `63.3%`）。五章依次拆清双扩展轴、覆盖选中落差、对数拐点与 `Qwen3.8-27B` 弹性治理，同步对照 `DeepSeek` 与 `Kimi` 方案。规格核对于 2026 年 11 月 16 日。
>
> **动手实践**：第 2 章提供零依赖的 Codex 连乘无偏 `Pass@k` 估计器与双分布 `Maj@k` 蒙特卡洛对账脚本；第 4 章提供百万级混合流量思考预算 ROI 确定性仿真器，完整核算弹性路由、优雅收束与沙箱早停的四笔账。

**主线位置**：上一篇 [ZTL-17｜后训练｜先验证奖励再训练](./17-verifiable-reward.md) 封堵了奖励刷分漏洞，回答了怎样在训练期激发长思维链。本篇接手模型上线后的推理期算力调配，算清多想几千词换来的真准确率与延迟账单，为 L4 层收官；下一篇迈入 L5 首篇 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md)，深入引擎诊断单步耗时与并发排队。

## 导读 · 先给结论

下文称 `Qwen3.8-27B` 为案例模型，`DeepSeek-R1/V4` 与 `Kimi K3` 为对照。

- **测试时计算沿串行加深与并行拓宽正交扩展，隐藏思考词全压在最贵的输出列**。串行 `<think>` 靠注意力回读支持原位推翻重来，但每多想 1 词就多走 1 步串行解码，首字答案延迟线性拉长；并行采 `k` 路可共享输入前缀且批解码不增链深，但单路之间无跨轨迹记忆[[1]](https://arxiv.org/abs/2408.03314)[[2]](https://arxiv.org/abs/2501.12948)[[3]](https://arxiv.org/abs/2309.06180)。
- **候选池命中不等于无标答交付选对，共性陷阱下越投越错**。小样本直抽方差超 `40%`，离线评测须采大池代入 Codex 连乘无偏估计器。错解离散时多数投票可逼近上限；一旦共性错解占 `45%` 而真解占 `25%`，采 64 路投票反而把准确率压低至 `2.6%`[[4]](https://arxiv.org/abs/2107.03374)[[5]](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py)[[6]](https://arxiv.org/abs/2203.11171)。
- **准确率随思考预算呈对数饱和，治理过度思考须兼防空转与返工**。面对简单查询放任数千词核验只会浪费高价输出额度；而在长程 Agent 排障中，盲目压成 `low` 会多触发 3 轮报错重试，总完工时间反比一次想透的 `medium / xhigh` 更慢[[7]](https://arxiv.org/abs/2412.21187)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[9]](https://arxiv.org/abs/2501.12599)。
- **严禁调小总长硬截断推理模型，应组合原生弹性档位与优雅收束**。硬砍总长会把模型截在未闭合的思考半途并吐出空答案；案例模型原生提供 `enable_thinking`、三档力度与跨轮保留开关，配合剩 128 词强插 `</think>` 即可平稳收尾[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.19393)。
- **百万混合流量按三级路由配沙箱验证早停，仿真测得压回 `15.5 s` 延迟并净省 `63.3%` 日账单**。65% 简单客服切零思考直出，25% 常规分析封顶 2K 软收束，10% 代码数理开 `xhigh` 并在单测通过时立即早停（L3 均耗 `1.18` 路）。配套确定性仿真显示综合准确率反升 `+0.30%`（`91.36%`），`Qwen3.8-27B` 单请求峰值显存较同档纯 GQA 直降 `68.3%`[[1]](https://arxiv.org/abs/2408.03314)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[11]](https://arxiv.org/abs/2505.09388)。

![百万混合流量全开长思考致账单涨五倍，弹性分档倒省六成](assets/18-test-time-compute/fig-01.svg)

**与系列其他文档的分工**：非零温度采样与标准误见 [ZTL-02｜数学｜条件概率、softmax 与采样](./02-softmax-sampling.md)，屋脊线判据与缓存公式见 [ZTL-06｜数学｜一张纸算清算力、显存与缩放](./06-compute-memory-scaling.md) 与 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md)，可验证强化见 [ZTL-13｜后训练｜奖励、策略梯度与 DPO 的数学](./13-rl-math.md) 与 [ZTL-17｜后训练｜先验证奖励再训练](./17-verifiable-reward.md)。本篇负责推理期思考预算分配与并行采样选型；底层引擎调度、内核优化与投机服务详见第 19～23 篇（从 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md) 起步），网关安全路由与评测分母规则详见第 27～28 篇（至 [ZTL-28｜工程｜先写评测再改系统](./28-eval.md)）。

## 第 1 章 · 两条正交扩展轴的毫秒与账单真账

上一篇 [ZTL-17｜后训练｜先验证奖励再训练](./17-verifiable-reward.md) 跑通了可验证奖励强化学习，基座由此涌现出自主反思的推理能力。本章将对比案例模型与先锋对照（DeepSeek-R1 的 61 层 MLA 编码器将长链 KV 缓存压至 `68.6 KiB/词`，Kimi K3 以 93 层深网架构支持极端长链推理）[[2]](https://arxiv.org/abs/2501.12948)[[12]](https://arxiv.org/abs/2607.24653)。随后团队把该模型推向日均 `100 万`次请求的企业混合工作台（建模设定：65% 简单问答抽取、25% 常规分析归因、10% 复杂代码数理排障）。

上线时若全量默认放开 `16,384` 最高思考上限，按第 4 章确定性仿真对账，全站 P95 首字答案延迟会从 `0.1 s` 飙升至 `48.6 s`，单日账单涨至近 5 倍（`$971.9 → $4,849.4`）。为什么把算力搬到测试期（TTC）会迅速推高延迟与账单[[1]](https://arxiv.org/abs/2408.03314)[[13]](https://openai.com/index/learning-to-reason-with-llms/)？下面先拆清串行加深与并行拓宽两条物理扩展轴，算透隐藏思考词背后的毫秒、显存与费用真账。

### 1.1 串行回溯与并行采样的物理分野

在传统指令微调模型中，回答简单常识与求解竞赛代数题走过的矩阵层数完全固定。测试时计算打破了静态限制，沿两条正交轴动态注入算力[[1]](https://arxiv.org/abs/2408.03314)：

- **串行扩展：单序列长思维链原位纠错**。早期方法靠少样本思维链（CoT）引导分步推演[[14]](https://arxiv.org/abs/2201.11903)；到了现代推理模型，均原生支持先输出数千词隐藏思考块再给结论[[2]](https://arxiv.org/abs/2501.12948)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[12]](https://arxiv.org/abs/2607.24653)。自注意力与线性状态能实时读取前文推导，发现矛盾时当场推翻重算，代价是每多想 1 词，关键路径就必须串行多走 1 个带宽受限的解码步。
- **并行扩展：同提示多路独立采样**。固定提示词并开启非零温度采样 $`k`$ 条轨迹，最后由投票或验证器择优交付[[6]](https://arxiv.org/abs/2203.11171)[[15]](https://arxiv.org/abs/2305.20050)。回顾 [ZTL-06｜数学｜一张纸算清算力、显存与缩放](./06-compute-memory-scaling.md) 判据，把 16 条轨迹合批解码时，权重读一次即可服务 16 行激活，单步耗时仅微增一两成；开启前缀缓存后，输入预填只算一次且只存一份[[3]](https://arxiv.org/abs/2309.06180)。短板是多条轨迹彼此隔离无记忆，遇到长链路难题可能同摔在一处[[1]](https://arxiv.org/abs/2408.03314)。

### 1.2 隐藏思考词的毫秒、费用与显存代价

许多刚接入推理模型的工程师误以为折叠的灰色思考框只是前端展示效果，用户看到的回答不过百来字，理应既快又省。摊开解码循环与商业价目表就会看清事实：**折叠的每个思考词都跑完了自回归解码，100% 计入单价最高的 Output Token 列**[[2]](https://arxiv.org/abs/2501.12948)[[13]](https://openai.com/index/learning-to-reason-with-llms/)。

先建立双里程碑时延方程。记预填耗时、单步耗时、思考词数与答案词数，用户首字答案延迟与总耗时分别满足：

```math
T_{\text{first-ans}} = \mathrm{TTFT} + N_{\text{think}} \cdot t_{\text{token}}
```

```math
T_{\text{total}} = \mathrm{TTFT} + (N_{\text{think}} + N_{\text{ans}}) \cdot t_{\text{token}}
```

代入代码排障单手算核对：设输入 `1,000` 词，预填 `0.14 s`，单步 `8.0 ms`。若后台串行思考 `8,000` 词后吐出 `120` 词结论，用户必须等待 `64.14 s` 才能看到正文首字，整单总耗时 `65.10 s`，隐藏思考占了 `98.5%` 的等待时间。反观同等词预算的“并行 16 路 × 500 词”，首字答案仅需 `3.73 s`，总耗时 `4.86 s`，比串行长链快 `13.4` 倍。

再看商业计费账单。主流大模型 API 的输入输出目录价普遍存在 `1:3` 至 `1:8` 的价差，例如 `Qwen3.8-Flash` 目录价为输入 `1 元`、输出 `3 元`每百万词[[16]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)。根源正是硬件效率差距：1,000 个输入词可一次并行预填算完，8,000 个思考词却迫使 GPU 串行重搬 8,000 趟权重。按 `1:4` 价差（输入 `0.50`、输出 `2.00 美元/百万词`）核算，输入仅花 `0.050 美分`，结论花 `0.024 美分`，隐藏思考词却耗费 `1.600 美分`，占整单账单的 `95.6%`。

同时，吐完结论末字前，整段 8,000 词思考链必须完整驻留显存。按 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md) 规格对比峰值序列 `9,120` 词下的单请求显存：纯 GQA 基线（`256 KiB/词`）从无思考的 `280.0 MiB` 涨至 `2,280.0 MiB`[[11]](https://arxiv.org/abs/2505.09388)；DeepSeek-R1 靠 61 层 MLA 编码器（隐空间维度 `576`）压至 `611.2 MiB`，仅为纯 GQA 的 `27%`；以某线性注意力混合 MoE 为例，`93` 层里只有 `24` 层保留 MLA 潜空间缓存（BF16 约 `27.0 KiB/词`，约为纯 GQA 的 `11%`，其余 `69` 层 KDA 维护定长状态，此处未计入）[[12]](https://arxiv.org/abs/2607.24653)[[17]](https://arxiv.org/abs/2412.19437)；案例模型靠 48 层 `Gated DeltaNet` 固定 `144.0 MiB` FP32 状态加 16 层全局 GQA 按 `64.0 KiB/词` 增长（占 `570.0 MiB`），合计 `714.0 MiB`，线性膨胀斜率较纯 GQA 直降 `75%`[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[12]](https://arxiv.org/abs/2607.24653)。

![隐藏思考词全走串行解码且占单请求九成五以上输出账单](assets/18-test-time-compute/fig-02.svg)

对照上方画板的时间轴可见两条扩展轴的物理分野：串行长链把八千个思考词串成单线程接力，首字答案被迫推迟一分多钟；并行采样把十六条短链叠成宽矩阵合批解码，共享一次提示预填与权重读取，但能否挑中真解全看下游选择器。阅读下表时重点比对时延与显存两行的扣费规则：

| 四笔账与机制维度 | 并行拓宽（同提示采 `k` 路短链） | 串行加深（单路长 `<think>`） | 正交混合（`k` 路长链投票或早停） |
|---|---|---|---|
| 效果账（解题边界） | 拓宽局部搜索覆盖面；单路无跨轨迹纠错，强依赖选择器 | 支持跨步回读、证伪与推翻重来；擅长深耦合数理与代码排障 | 竞赛攻坚上限最高（如 R1 采 8 路投票推高 AIME 分数） |
| 时延账（首字答案） | 极快：`k` 路合批共享权重读取，链深短（千词级仅数秒） | 极慢：$`T_{\text{first-ans}}`$ 随 $`N_{\text{think}}`$ 严格线性增长 | 无早停时受最慢长尾轨迹拖累；配验证通过早停可快速削峰 |
| 显存账（缓存形态） | 共享 1 份输入前缀；`GDN/KDA` 状态池须按 $`k`$ 路并发扣费 | 单路定长态仅 1 份；全局 KV 随 $`N_{\text{think}}`$ 持续驻留增长 | 状态池乘 $`k`$ 且长链 KV 叠加，易触顶触发引擎抢占重算 |
| 成本账（Token 费） | 高价输出费乘 $`k`$ 倍；若挂神经重排器还需另计判分卡时 | 隐藏思考词全额按 Output 计价，常吞掉整单 90% 以上预算 | 开销正比于 $`k \cdot N_{\text{think}}`$ ，仅限高价值攻坚或离线蒸馏造数 |

> **工程陷阱：开启并行采样时忘改默认贪心配置（`temperature = 0`）**。贪心解码只会吐出 16 份一模一样的重复文本，白花 16 倍预算却与单路准确率毫无区别。并行采样须对齐官方采样规范——案例模型思考模式设 `T = 1.0, top_p = 0.95, top_k = 20`（非思考设 `T = 0.7`），对照模型设 `T = 0.6`——并监控去重候选数[[2]](https://arxiv.org/abs/2501.12948)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

并行采 16 路短链靠前缀共享仅需 `4.86 s` 就能跑完同等词数，但不少团队看到离线评测里 `Pass@16` 高达 `85%` 便切流上线，结果生产环境没有标准答案帮忙挑考卷，交付准确率跌回 `58%`。下一章拆解覆盖上限与真实交付之间的落差。

## 第 2 章 · 覆盖率上限与交付分的落差

为什么离线榜单上亮眼的 `Pass@16 = 85%`，搬到真实用户流量就缩水成 `58%`？根源在于混淆了两个统计量：**`Pass@k` 测量的是配齐先知裁判（Oracle）后的候选池覆盖上限**，而线上面对未知新题时没有标准答案，只能靠多数投票（`Maj@k`）或外部验证器挑出唯一一条回复交付[[1]](https://arxiv.org/abs/2408.03314)[[4]](https://arxiv.org/abs/2107.03374)。下面先算准零偏差的覆盖率基准，再厘清无标答选择器的失灵边界。

### 2.1 Codex 连乘无偏估计器：消除小样本波动

先严格定义 `Pass@k`：对同题独立采样 $`k`$ 条候选解，只要至少有 1 条通过单测或标答判等，即记覆盖成功；设单次答对概率为 $`p`$ ，理论真值为 $`1 - (1 - p)^k`$ [[4]](https://arxiv.org/abs/2107.03374)。

离线评测时真实 $`p`$ 未知。若图省钱每题只采 5 条测 `Pass@5`，单题结果非 `0` 即 `1`，抽样标准差高达 `0.428`，换颗随机种子榜单就波动数个点（回顾 [ZTL-02｜数学｜条件概率、softmax 与采样](./02-softmax-sampling.md)）。反过来若先采大样本池（标准取 `n = 64`），数出答对条数后直接代入插件式，凸函数按琴生不等式又会引入系统性向下低估偏差。

为此 Chen 等人在 Codex 论文中导出了零偏差的**超几何无偏估计器**[[4]](https://arxiv.org/abs/2107.03374)[[5]](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py)。从已采出的 $`n`$ 条总样本（含 $`c`$ 条正解）中不放回取 $`k`$ 条，无偏公式写为：

```math
\mathrm{Pass}@k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} = 1 - \prod_{i = n - c + 1}^{n} \left(1 - \frac{k}{i}\right)
```

右端连乘式是生产评测库的标准写法[[5]](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py)，逐项乘 `1 - k/i` 将因子稳定在 `(0, 1)` 内，避开 `64!` 浮点溢出。手算小例核对：某题采 `n = 6` 条，通过单测 `c = 2` 条，错解 `4` 条，任取 2 条错解有 `6` 种，从 6 条取 2 条有 `15` 种，无偏 `Pass@2 = 1 - 6/15 = 60.0%`；若误套有偏式 $`1 - (1 - 2/6)^2 \approx 55.6\%`$ ，单题低估了 `4.4` 个百分点。

### 2.2 多数投票的失灵边界与外部验证器

从 `k = 16` 条候选盲选 1 条交付，最常用的无监督手段是**自洽多数投票**（Self-Consistency，记作 `Maj@k`），提取每条轨迹末尾结论并选票数最高者交付[[6]](https://arxiv.org/abs/2203.11171)。投票生效还是失灵，取决于错误分布形态：

- **分布甲（错解离散、正解聚焦）：投票稳步逼近上限**。设真解概率 `p_0 = 0.25`，其余 `75%` 错误概率平摊在 15 种粗心算错值上（各占 `0.05`）。采样数从 `k = 1` 扩至 `5, 16, 64` 时，真解凭 5 倍密度优势胜出，`Maj@k` 依次升至 `39.4%`、`71.7%` 与 `99.2%`，顺利逼近覆盖上限。
- **分布乙（系统性认知陷阱）：采再多路也会高置信度选错**。一旦题目暗藏概念陷阱，模型会以 `p_1 = 0.45` 的最高概率反复掉进同一共性错解，真解仍占 `0.25`，其余 6 种错解各占 `0.05`。此时覆盖率 `Pass@16` 依然高达 `99.0%`，然而多数投票依大数定律把第一大众数推上首位，`Maj@16` 反从单次的 `25.0%` 跌至 `16.4%`，采到 `k = 64` 更跌至 `2.6%`。真实题库混杂离散错与共性陷阱，正是榜单 `85%` 上线跌回 `58%` 的根源。
- **外部验证器过滤（沙箱单测 / PRM 重排）：跨越盲区的关键**。要填平落差，选择器必须引入独立于生成偏见的外部判据[[1]](https://arxiv.org/abs/2408.03314)[[15]](https://arxiv.org/abs/2305.20050)：代码场景复用 [ZTL-17｜后训练｜先验证奖励再训练](./17-verifiable-reward.md) 隔离沙箱跑单测筛除报错解，无单测数理场景挂载过程奖励模型（PRM）重排[[15]](https://arxiv.org/abs/2305.20050)。

下面用蒙特卡洛模拟验证这两种错误分布的投票演化轨迹，每种条件下采样 `50,000` 次独立试验。

![候选池命中不等于选对：共性认知陷阱下越投票越错](assets/18-test-time-compute/fig-03.svg)

上方画板直观揭示了无验证器时的饱和天花板：只要最大共性错解概率 $`p_{\text{trap}}`$ 高于真解概率 $`p_0`$ ，多数投票随采样数增大的渐近极限就会直接归零，盲目扩充并行路数只会让覆盖率与实际交付率之间的剪刀差越拉越大。下方自包含脚本同步验证了连乘无偏 `Pass@k` 的方差压缩效应，以及两种错误分布下 `Maj@k` 截然相反的演化轨迹：

*Codex 连乘无偏 Pass@k 方差核验与双错误分布 Maj@k 蒙特卡洛对账*

```python
from collections import Counter
import numpy as np

def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Chen et al. (Codex) 连乘无偏估计器，规避大阶乘溢出与插件式低估偏差"""
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))

def sim_maj_at_k(probs, k: int, trials: int = 50000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(probs), size=(trials, k), p=probs)
    wins = 0.0
    for row in draws:
        cnt = Counter(row)
        mx = max(cnt.values())
        top = [ans for ans, v in cnt.items() if v == mx]
        if 0 in top:  # 下标 0 为唯一真解，平票时等概率随机打破
            wins += 1.0 / len(top)
    return wins / trials

probs_a = [0.25] + [0.05] * 15           # 分布甲：真解 25%，15 种离散错解各占 5%
probs_b = [0.25, 0.45] + [0.05] * 6      # 分布乙：真解 25%，共性陷阱错解占 45%
for tag, pr in [("分布甲-错解离散", probs_a), ("分布乙-共性陷阱", probs_b)]:
    for k in (1, 5, 16, 64):
        pk = 1.0 - (1.0 - pr[0]) ** k
        mk = sim_maj_at_k(pr, k)
        print(f"{tag} k={k:2d} | 真Pass@k={pk:.4f} | Maj@k={mk:.4f}")

rng = np.random.default_rng(7)
raw_k5 = (rng.random((2000, 5)) < 0.25).any(axis=1).astype(float)
unb_n64 = [pass_at_k_unbiased(64, int(c), 5) for c in rng.binomial(64, 0.25, size=2000)]
print("直抽 n=5  估 Pass@5 均值/标准差:", round(float(raw_k5.mean()), 4), round(float(raw_k5.std()), 4))
print("池化 n=64 估 Pass@5 均值/标准差:", round(float(np.mean(unb_n64)), 4), round(float(np.std(unb_n64)), 4))
```

*输出*

```text
分布甲-错解离散 k= 1 | 真Pass@k=0.2500 | Maj@k=0.2503
分布甲-错解离散 k= 5 | 真Pass@k=0.7627 | Maj@k=0.3939
分布甲-错解离散 k=16 | 真Pass@k=0.9900 | Maj@k=0.7173
分布甲-错解离散 k=64 | 真Pass@k=1.0000 | Maj@k=0.9923
分布乙-共性陷阱 k= 1 | 真Pass@k=0.2500 | Maj@k=0.2503
分布乙-共性陷阱 k= 5 | 真Pass@k=0.7627 | Maj@k=0.2511
分布乙-共性陷阱 k=16 | 真Pass@k=0.9900 | Maj@k=0.1640
分布乙-共性陷阱 k=64 | 真Pass@k=1.0000 | Maj@k=0.0262
直抽 n=5  估 Pass@5 均值/标准差: 0.7585 0.428
池化 n=64 估 Pass@5 均值/标准差: 0.7641 0.0847
```

逐段拆解上述统计实现：`pass_at_k_unbiased` 先判 `n - c < k` 边界（错解不足 $`k`$ 条时必中真解返 `1.0`），再用向量化连乘 `1.0 - k / np.arange(...)` 替代大阶乘相除，规避 `64!` 浮点溢出；`sim_maj_at_k` 统计候选票数后，对并列最高票按 `1.0 / len(top)` 均分胜率，消除下标偏置。

复盘输出读数可见两重警讯：分布甲中错解平摊，`Maj@64` 顺滑涨至 `0.9923` 贴近上限；分布乙受 `45%` 共性陷阱支配，`Maj@64` 反跌至 `0.0262`。末尾对比同时证实：每题直抽 `n=5` 的标准差高达 `0.428`，改用池化 `n=64` 代入无偏式后标准差压至 `0.0847`，评测稳定性提升五倍。

> **工程陷阱：拿着论文的 `Pass@16` 承诺线上业务准确率，或汇报时隐瞒样本池 `n`**。开放问答没有单测可跑时，高频共性错解会让投票失灵，立项按 `Pass@16 = 85%` 签下的 SLA 上线可能缩水至 `58%`；小池直抽还会让每次评测波动数个百分点。离线评测须统一固定 `n = 64` 调无偏连乘式，立项评审同表并列汇报 `Pass@1`、`Maj@k` 与带验证器的 `Best-of-k`[[1]](https://arxiv.org/abs/2408.03314)[[4]](https://arxiv.org/abs/2107.03374)。

无验证器时盲目并行投票救不了深层逻辑，单路串行 `<think>` 成了主流推理模型的主力。但放开串行思考预算到 `16K` 后，为什么模型算“`15 × 16`”也会空转三千词，而在多轮 Agent 中压得太短又会报错返工？

## 第 3 章 · 对数饱和与线性账单的剪刀差

放开单路串行思考预算后，线上立刻陷入简单题冲高账单与复杂 Agent 报错返工的两难境地。本章先刻画思考长度的对数边际收益规律，再拆解以 `Qwen3.8-27B` 为代表的弹性思考控制接口[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.19393)。

### 3.1 准确率对数增长，成本线性上涨

把思考词数上限从百词一路拉升至三万词，模型准确率与推理成本遵循截然不同的两条曲线[[1]](https://arxiv.org/abs/2408.03314)[[13]](https://openai.com/index/learning-to-reason-with-llms/)。在有效推理区间内，解题准确率呈**分段对数饱和增长**，单请求首字延迟与输出费用却随实际吐词量呈**严格线性上涨**：

```math
\mathrm{Acc}(B_{\text{think}}) \approx \min\!\left(\mathrm{Acc}_{\max},\; \mathrm{Acc}_0 + \gamma \ln\!\left(1 + \frac{B_{\text{think}}}{B_0}\right)\right), \qquad \mathrm{Cost}(N_{\text{think}}) = c_{\text{in}} + N_{\text{think}} \cdot P_{\text{out}}
```

对准确率方程求导可得边际提点率 $`\mathrm{d}\mathrm{Acc} / \mathrm{d}B_{\text{think}} = \gamma / (B_0 + B_{\text{think}})`$ ，每多投一千词换来的精度增益随预算基数成反比衰减；反观成本导数恒等于输出单价 $`P_{\text{out}}`$ 。当边际提点换算的业务价值跌破单词计费时，后续生成的思考词全在制造净亏损。

两条曲线由此拉开了工程剪刀差。在复杂代码与竞赛数学题上，预算从零扩到数千词这一段准确率爬升最快；跨过模型的固有能力拐点后，对数曲线贴近水平渐近线，继续放宽到 `32K` 词的增益很小，账单与延迟却线性上涨[[1]](https://arxiv.org/abs/2408.03314)[[10]](https://arxiv.org/abs/2501.19393)。

在占日常流量大头的简单任务上，这种失配更演变为**过度思考**（Overthinking）[[7]](https://arxiv.org/abs/2412.21187)。向未控长的推理模型提问“`15 × 16` 等于几”，模型在前 40 个思考词就已算出 `240`，却惯性触发反复自检——依次用乘法分配律、竖式进位与同余验算，空转三千词才闭合思考标签。

追查 [ZTL-17｜后训练｜先验证奖励再训练](./17-verifiable-reward.md) 的训练根因：纯结果奖励 GRPO 中，靠长链反思救回来的难题常拿到高优势梯度，策略网络遂将转折自检词与正回报强绑定；缺少长度约束时，简单题也会机械复读自疑模板，常识分类题甚至因反复自我怀疑把最初选对的答案改错[[7]](https://arxiv.org/abs/2412.21187)[[9]](https://arxiv.org/abs/2501.12599)。训练侧的治本方案是 `Kimi k1.5` 提出的同提示**长短对比惩罚**（Long2Short RL）：同为正解时奖短罚长，答错则不给短链分，从源头削减三至五成空转词[[9]](https://arxiv.org/abs/2501.12599)。

### 3.2 四层弹性思考控制接口

光靠训练期压缩均值还不够，面对多样的线上请求，推理期必须具备按单调度的阀门。以案例模型为代表的新一代开源旗舰沉淀出四层原生接口[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.19393)[[11]](https://arxiv.org/abs/2505.09388)：

- **零思考直答快道（`enable_thinking: false`）**。针对意图识别、字段抽取、翻译与 FAQ 问答，直接在模板传入 `enable_thinking=False`（配 `T = 0.7, top_p = 0.80`），模板预填空的闭合块跳过思考阶段，实现零思考词开销与百毫秒级首字响应[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[11]](https://arxiv.org/abs/2505.09388)。
- **三级弹性思考深度（`reasoning_effort`）**。开启思考模式后（配 `T = 1.0, top_p = 0.95, top_k = 20`），按请求传入三档力度：`low` 仅做数百词快速核对，`medium` 展开一两千词结构化归因，`xhigh` 放开约 `5,200` 词深推演，精准服务 10% 的复杂代码数理攻坚[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[13]](https://openai.com/index/learning-to-reason-with-llms/)。
- **跨轮思考保留（`preserve_thinking`）与防返工**。普通多轮对话拼接上下文时须剥离历史思考草稿防膨胀[[2]](https://arxiv.org/abs/2501.12948)；多步代码排障 Agent 则开启 `preserve_thinking=True` 复用状态检查点与前缀缓存[[3]](https://arxiv.org/abs/2309.06180)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。示意对比显示，盲目压成 `low` 会多触发 3 轮报错重试（耗 `38 s`），而 `medium / xhigh` 配跨轮保留 2 轮即修通，总耗时反压回 `21 s`[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- **预留收尾窗口的强制闭合（Budget Forcing）**。长尾请求逼近预算上限时，借鉴 `s1` 免重训干预法[[10]](https://arxiv.org/abs/2501.19393)，在思考词触及缓冲线（如上限前 `128` 词）时由引擎强制注入闭合标签 `\n</think>\n`，让模型汇总已有推导写出结论，消除超限空答事故。

![准确率随思考对数饱和，Agent 盲砍低档反致报错返工更慢](assets/18-test-time-compute/fig-04.svg)

上方画板展示了对数饱和形状与 Agent 返工时间线示意（图中 L3 起止值取初版示意，第 4 章确定性仿真给出零思考档 `52.1%` 至投产早停档 `91.4%` 的完整对账）。零思考档与 `low / medium` 档承接九成日常请求并在对数拐点前及时收手，仅把长预算拨给 `xhigh` 攻坚档，再靠末端 `</think>` 强制注入兜住超限风险。

> **工程陷阱：直接调小通用 `max_tokens = 512` 来限制推理模型省钱**。`max_tokens` 限制的是思考加答案总长，第 512 词截断时若尚未闭合思考块，下游收到的就是空白正文；按 [ZTL-28｜工程｜先写评测再改系统](./28-eval.md) 规则空答须留在总分母中记 0 分。应改用原生 `reasoning_effort` 配预留缓冲区的 `</think>` 收束[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.19393)。

下表给出基于案例模型弹性思考机制的线上业务四档治理规范速查表：

| 思考档位配置 | 典型适用任务场景 | 采样与跨轮历史规则 | 预算上限与尾延迟兜底 |
|---|---|---|---|
| 零思考直答档（`enable=False`） | FAQ 客服问答、结构化抽取、意图分类、多语种翻译 | `T=0.7, top_p=0.80`；历史天然无思考块 | 思考词固定为 `0`；首字答案压在 `0.15 s` 内 |
| 轻量核验档（`effort=low`） | 单表简单 SQL、格式合规改写、短文本情感与风险复核 | `T=1.0, top_p=0.95`；多轮普通对话剥离旧思考 | 软目标约 `400` 词；达 `768` 词注 `</think>` 收尾 |
| 均衡分析档（`effort=medium`） | 多维财报归因、常规业务代码生成、标准多步应用题 | 普通对话剥离旧思考；多步工具流开 `preserve` | 封顶 `2,048` 词；在第 `1,920` 词强插 `</think>` 保底 |
| 极限攻坚档（`effort=xhigh`） | 跨文件 SWE 故障定位、复杂算法修复、竞赛数理证明 | Agent 必开 `preserve_thinking` 防跨轮重复重推 | 上限 `8K～16K` 词；挂载沙箱单测一过立即早停 |

看清对数饱和与线性账单的剪刀差、配齐四层弹性控制接口后，下一章把复杂度路由、分档限额与沙箱早停放进同一套确定性蒙特卡洛仿真器里，完整对账四套方案的四笔账。

## 第 4 章 · 三级路由与早停的线上验证

现在对第 1 章的日均 `1,000,000` 次混合请求工作台进行建模仿真对账。先列出建模设定前提（业务流量结构、单价与稳态引擎延迟为预设建模参数，四套方案的准确率、P95 首字延迟、峰值显存与日账单均为下方确定性蒙特卡洛仿真脚本实算得出）：流量配比设为 `65%` L1 简单问答抽取（输入均长 `800` 词）、`25%` L2 常规分析归因（`1,100` 词）、`10%` L3 复杂代码数理排障（`1,200` 词）；稳态引擎参数取预填 `0.14 s`、单步解码 `8.0 ms`，目录单价取输入 `0.50` / 输出 `2.00` 美元每百万词。

### 4.1 四套方案的确定性蒙特卡洛仿真对账

仿真以固定随机种子对 `20,000` 条配对请求按共享潜在难度 `diff_z` 生成对数正态思考词长，缩放至日均 `100 万`请求同台对比四套方案：`V0` 全量禁思考、`A` 故障态全量默认 `xhigh`（上限 `16K`）、`B` 全量硬设 `max_tokens = 1,000` 截断，以及 `C` 投产态三级弹性路由加软收束与沙箱早停。显存侧同步对比案例模型（`144.0 MiB` 定长态加 `64.0 KiB/词`）与纯 GQA 基线 `Qwen3-32B`（`256.0 KiB/词`）[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[11]](https://arxiv.org/abs/2505.09388)。早高峰突发流量引起的引擎排队抖动与状态池争用在离线仿真中标为**未实测**，灰度上线前须在目标集群按峰值 QPS 压测核验[[3]](https://arxiv.org/abs/2309.06180)。

*日均 100 万混合流量四套思考预算治理方案 ROI 与双架构峰值显存对账模拟器*

```python
import numpy as np

N_REQ, N_SIM = 1_000_000, 20_000
P_IN, P_OUT = 0.50, 2.00             # 美元 / 百万词（1:4 输入输出价差）
TTFT_S, TPOT_S = 0.14, 0.008         # Prefill 0.14s, 单步 Decode 8.0ms
KV_QW38_KIB, GDN_MIB = 64.0, 144.0   # 案例模型: 64 KiB/词 + 144 MiB FP32 GDN定长态
KV_QW32_KIB = 256.0                  # 对照 Qwen3-32B 纯 GQA: 256 KiB/词

# 混合流量三层参数: (占比, 输入词, 直答词, 推理结论词, log思长μ, log思长σ, 无思logit基准, 满思logit增益)
TIERS = [
    (0.65,  800, 180, 120, 6.95, 0.72,  4.25, -0.06),  # L1-简单问答抽取（过度思考微跌）
    (0.25, 1100, 360, 220, 7.50, 0.65,  1.45,  1.50),  # L2-常规分析归因
    (0.10, 1200, 500, 260, 8.26, 0.76,  0.10,  2.85),  # L3-硬核代码数理
]

# 方案配置: 每层 (effort倍率, 思考上限, 软注入</think>, 最大路数k_max), 路由日费$, 路由耗时s
# 口径铁律: 未闭合 </think> 的截断空答样本一律留在总分母中记 0 分！
PLANS = {
    "V0: 全量禁思考 (enable=False)":  ([(0.0,     0, False, 1), (0.0,     0, False, 1), (0.0,     0, False, 1)],  0.0, 0.000),
    "A: 故障态全开 xhigh (上限16K)":  ([(1.0, 16384, False, 1), (1.0, 16384, False, 1), (1.0, 16384, False, 1)],  0.0, 0.000),
    "B: 全量粗暴硬砍 (max_tokens=1K)":([(1.0,   880, False, 1), (1.0,   780, False, 1), (1.0,   740, False, 1)],  0.0, 0.000),
    "C: 弹性分档路由 + 早停 (投产)":  ([(0.0,     0, False, 1), (0.40, 1920, True,  1), (0.35, 5200, True,  2)], 25.0, 0.004),
}

rng = np.random.default_rng(2026)
tier_id = rng.choice(len(TIERS), size=N_SIM, p=[t[0] for t in TIERS])
diff_z = rng.standard_normal(N_SIM)  # 请求级共享潜在难度（正值越难，思考越长且直答越难）

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def eval_plan(tier_cfg, r_usd, r_lat):
    prng = np.random.default_rng(202604)
    in_tok = np.empty(N_SIM)
    out_tok = np.empty(N_SIM)
    th_first = np.empty(N_SIM)
    pk_seq = np.empty(N_SIM)
    correct = np.zeros(N_SIM)
    trunc_cnt, l3_k_sum, l3_n = 0, 0, 0

    for idx, (_, nin, nv0, nth, mu, sig, b0, g_th) in enumerate(TIERS):
        m = (tier_id == idx)
        cnt = int(m.sum())
        z = diff_z[m]
        eff, cap, soft_close, k_max = tier_cfg[idx]
        in_tok[m] = nin

        if eff == 0.0:
            th_first[m] = 0.0
            out_tok[m] = nv0
            pk_seq[m] = nin + nv0
            correct[m] = (prng.random(cnt) < sigmoid(b0 - 2.0 * z)).astype(float)
            continue

        # 所需思考长度服从与潜在难度正相关的对数正态分布
        l_need1 = np.exp(mu + np.log(eff) + 0.30 * z + sig * prng.standard_normal(cnt))
        if soft_close:
            th1 = np.minimum(l_need1, cap)
            closed1 = np.ones(cnt, dtype=bool)
            prog1 = np.minimum(1.0, th1 / np.maximum(l_need1, 1.0))
        else:
            closed1 = (l_need1 <= cap)
            th1 = np.where(closed1, l_need1, cap)
            prog1 = np.where(closed1, 1.0, 0.0)
            trunc_cnt += int((~closed1).sum())

        # 闭合样本按思考覆盖进度获得难度对抗增益；未闭合 </think> 严格记 0 分
        eff_gain = g_th * (0.82 + 0.18 * min(eff, 1.0)) * (1.0 - np.exp(-2.5 * prog1))
        p1 = np.where(closed1, sigmoid(b0 + eff_gain - 2.0 * z), 0.0)
        ok1 = prng.random(cnt) < p1
        ans1 = np.where(closed1, nth, 0.0)

        if k_max == 1:
            th_first[m] = th1
            out_tok[m] = th1 + ans1
            pk_seq[m] = nin + th1 + ans1
            correct[m] = ok1.astype(float)
        else:
            # 沙箱单测早停：首路通过立即停机；未通过的难题触发第 2 路（保留共享难度 z）
            need2 = ~ok1
            l_need2 = np.exp(mu + np.log(eff * 1.4) + 0.30 * z + sig * prng.standard_normal(cnt))
            th2 = np.minimum(l_need2, cap)
            prog2 = np.minimum(1.0, th2 / np.maximum(l_need2, 1.0))
            p2 = sigmoid(b0 + g_th * (0.82 + 0.18 * min(eff * 1.4, 1.0)) * (1.0 - np.exp(-2.5 * prog2)) - 2.0 * z)
            ok2 = prng.random(cnt) < p2
            th_first[m] = np.where(need2, np.maximum(th1, th2), th1)
            out_tok[m] = (th1 + ans1) + np.where(need2, th2 + nth, 0.0)
            pk_seq[m] = nin + (th1 + ans1) + np.where(need2, th2 + nth, 0.0)
            correct[m] = (ok1 | (need2 & ok2)).astype(float)
            if idx == 2:
                l3_k_sum += cnt + int(need2.sum())
                l3_n += cnt

    acc = 100.0 * correct.mean()
    l3_acc = 100.0 * correct[tier_id == 2].mean()
    p95_first_s = r_lat + TTFT_S + float(np.percentile(th_first, 95)) * TPOT_S
    pk_tier_p95 = max(float(np.percentile(pk_seq[tier_id == i], 95)) for i in range(len(TIERS)))
    qw38_mib = GDN_MIB + pk_tier_p95 * KV_QW38_KIB / 1024.0
    qw32_mib = pk_tier_p95 * KV_QW32_KIB / 1024.0
    scale = N_REQ / N_SIM
    usd = (in_tok.sum() * scale / 1e6) * P_IN + (out_tok.sum() * scale / 1e6) * P_OUT + r_usd
    k_eff = (l3_k_sum / l3_n) if l3_n else 1.0
    return acc, l3_acc, p95_first_s, qw38_mib, qw32_mib, usd, 100.0 * trunc_cnt / N_SIM, k_eff

a_bill, a_acc = 0.0, 0.0
for name, (cfg, r_usd, r_lat) in PLANS.items():
    acc, l3, p95_s, m38, m32, usd, tr, keff = eval_plan(cfg, r_usd, r_lat)
    if name.startswith("A:"):
        a_bill, a_acc = usd, acc
    extra = f" | 截断:{tr:4.1f}%" if tr > 0 else (f" | L3均路:{keff:.2f}" if keff > 1.0 else "")
    print(f"{name:32s} | 综合:{acc:5.2f}% (L3:{l3:4.1f}%) | P95首字:{p95_s:4.1f}s | "
          f"Qwen3.8:{m38:6.1f}MiB (32B:{m32:6.1f}MiB) | 日费:${usd:6.1f}{extra}")
print(f"投产态 C 相对故障态 A: 综合准确率 {acc - a_acc:+.2f}% | 单日账单净省 {100*(1 - usd/a_bill):.1f}%")
```

*输出*

```text
V0: 全量禁思考 (enable=False)         | 综合:84.02% (L3:52.1%) | P95首字: 0.1s | Qwen3.8: 250.2MiB (32B: 425.0MiB) | 日费:$ 971.9
A: 故障态全开 xhigh (上限16K)           | 综合:91.06% (L3:81.6%) | P95首字:48.6s | Qwen3.8:1243.0MiB (32B:4396.0MiB) | 日费:$4849.4 | 截断: 0.6%
B: 全量粗暴硬砍 (max_tokens=1K)        | 综合:29.39% (L3: 1.9%) | P95首字: 7.2s | Qwen3.8: 265.2MiB (32B: 485.0MiB) | 日费:$2020.1 | 截断:69.7%
C: 弹性分档路由 + 早停 (投产)              | 综合:91.36% (L3:91.4%) | P95首字:15.5s | Qwen3.8: 682.4MiB (32B:2153.5MiB) | 日费:$1781.0 | L3均路:1.18
投产态 C 相对故障态 A: 综合准确率 +0.30% | 单日账单净省 63.3%
```

逐段拆解蒙特卡洛模拟器核心方程：脚本对 `20,000` 条抽样请求赋予共享潜在难度 `diff_z`，并按对数正态分布生成各层所需思考词长，配对评估四套预算策略。注意方案 `B` 严守评测分母契约：在原 `xhigh` 思考长度分布下直接硬砍 `max_tokens = 1,000`，导致 `69.7%` 样本未闭合 `</think>` 且全部留在分母记零，综合准确率暴跌至 `29.39%`（L3 仅剩 `1.9%`）。显存计算行则按最重分层的 P95 峰值词数，同步对账 `Qwen3.8-27B` 双态缓存与 `Qwen3-32B` 纯线性缓存。

复盘末尾打印账单可见早停杠杆的威力：投产态 `C` 在 L3 上先以精简思考跑首路沙箱单测，仅对未通过的难题触发第 2 路，仿真测得实效平均路数仅 `1.18` 路，便将 L3 准确率从故障态 `A` 的 `81.6%` 推高至 `91.4%`、综合准确率反升 `+0.30%`（`91.36%`）。计入每日 `25 美元` 与 `4 ms` 路由开销后，全局 P95 首字延迟从 `48.6 s` 压至 `15.5 s`，`Qwen3.8` 单请求峰值显存从 `1,243.0 MiB` 压至 `682.4 MiB`，全站日费从 `4,849.4 美元` 降至 `1,781.0 美元`，净省 `63.3%`。

### 4.2 分层调度与沙箱早停的四笔账对齐

逐层复盘仿真输出给出的工程取舍依据：

- **故障态 A 与粗暴态 B 的各自缺陷**。全量禁思考的基线 `V0` 日费仅 `971.9 美元`、综合 `84.02%`，但 L3 难题仅 `52.1%`。故障态 `A` 全开 16K `xhigh` 后，占流量 `65%` 的 L1 简单问答被迫空转思考，非但没有显著提分（过度思考反微拖 L1），还把全局 P95 首字延迟推至 `48.6 s`、日费涨到 `4,849.4 美元`（`4.99×`）[[7]](https://arxiv.org/abs/2412.21187)。粗暴态 `B` 全站硬砍 `max_tokens = 1,000`，导致 `69.7%` 请求在闭合 `</think>` 前截断吐空串，综合准确率跌至 `29.39%`（L3 仅 `1.9%`）[[10]](https://arxiv.org/abs/2501.19393)。
- **投产态 C 的三层分级调度**。网关入口挂载微调的 `0.5B` 分类器，单次仅 `4 ms`、日成本 `25 美元`。65% 的 L1 简单单切入零思考直出，首字响应守在 `0.14 s`；25% 的 L2 分析单设 `medium` 档，在 `1,920` 词软注入 `</think>` 保底闭合；10% 的 L3 难题开启 `xhigh` 软收束配沙箱单测早停，仿真平均仅耗 `1.18` 路便将 L3 准确率推升至 `91.4%`[[1]](https://arxiv.org/abs/2408.03314)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- **四笔账同步改善**。前 90% 流量均收敛在 2K 思考以内，全局 P95 首字答案延迟从 `48.6 s` 压回 `15.5 s`，综合准确率升至 `91.36%`（`+0.30%`）；单请求峰值显存在案例模型上降至 `682.4 MiB`（较 `A` 省 `45.1%`，较同档 `32B` 的 `2,153.5 MiB` 省 `68.3%`）；单日总账单降至 `1,781.0 美元`（净省 `63.3%`）。

![三级弹性路由配单测早停，压回延迟并净省 61.2% 日账单](assets/18-test-time-compute/fig-05.svg)

对照上方画板可见账单失控主因（图中数字为简化初版手算示意，精确仿真对账口径见上节代码输出与下表）：故障态 `A` 的开销大头并非那 10% 的真难题，而是占流量六成五的简单问答空烧了近两千美元输出费；分档路由切掉零收益空转后，省出的预算刚好支撑复杂代码单开启双路验证早停。阅读下表时特别留意显存行与监控断言的联动关系：案例模型虽将单条长链峰值压至 `682.4 MiB`，但高并发下每多开一路采样都要独立占去一份 `144 MiB` GDN 状态槽，因此线上大盘必须同时盯紧定长状态池余量与分页 KV 抢占率。

| 四笔账核对列 | 故障态 A（全量默认 `xhigh`，仿真结果） | 投产态 C（弹性路由 + 早停，仿真结果） | 线上实时监控指标与熔断断言 |
|---|---|---|---|
| 效果账 | 综合 `91.06%`（L3 为 `81.6%`，截断 `0.6%`） | 综合 `91.36%`（反升 `+0.30%`，L3 达 `91.4%`） | 每日分层抽样评测；L3 误入零思考率 `< 1.0%` |
| 时延账 | 全局 P95 首字答案达 `48.6 s` | 全局 P95 首字答案压回 `15.5 s`（L1 仅 `0.14 s`） | 独立打点 `TTFT`、`T_first_ans` 与 `T_total` P95 |
| 显存账 | `Qwen3.8` 峰值 `1,243.0 MiB`（`32B` 达 `4,396.0 MiB`） | `Qwen3.8` 峰值压至 `682.4 MiB`（省 `45.1%`；较 `32B` 省 `68.3%`） | 同时盯紧 `GDN` 定长状态池余量与分页 KV 抢占率 |
| 成本账 | 日费 `4,849.4 美元`（较 `V0` 涨 `4.99×`） | 日费降至 `1,781.0 美元`（净省 `63.3%`） | 计费日志拆成 `N_in / N_think / N_ans` 三栏审计 |

> **工程陷阱：复杂度路由器直接按最大概率分类，未给边界模糊请求设向上升档兜底**。轻量分类器整体准确率即便很高，仍会把字数短但暗含陷阱的难题误判进零思考快道，导致隐蔽逻辑题答得敷衍。应设定非对称置信度门限：仅当简单类置信度高于 `0.92` 时才放行零思考快道，处于模糊区的请求一律向上兜底至均衡分析档，宁可多算几百词也不漏掉真难题[[1]](https://arxiv.org/abs/2408.03314)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

三级弹性路由配 `</think>` 软收束与沙箱单测早停跑通后，整个 L4 后训练与对齐层（第 13～18 篇）的六块拼图全部合龙。第 5 章收拢总账、核对清单与自测题，并衔接下一层的推理引擎调度。

## 第 5 章 · 测试时计算预算总账、核对清单与自测

走到这里，整个 L4 后训练与对齐层（第 13～18 篇）正式收官：一颗预训练基座先经监督掩码学会对话规矩，再借偏好对齐压住冗长废话，随后在无后门沙箱里涌现深度回溯推理，最终在线上靠弹性思考分档与验证早停兼顾准确率与成本。本章归档 L4 毕业总图、8 项投产核对清单与 5 道定量自测题[[2]](https://arxiv.org/abs/2501.12948)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[12]](https://arxiv.org/abs/2607.24653)。

### 5.1 L4 后训练六篇能力跃迁总账与上线核对清单

下图将 L4 六篇的核心工程防线，以及案例模型（27B 权重约 `54 GB` BF16 格式）与对照模型三大前沿谱系在后训练及测试时扩展上的技术落点汇入同一张总账画板：

![L4 后训练六篇全栈合龙：从对齐母方程到弹性思考预算治理](assets/18-test-time-compute/fig-06.svg)

> **上线前核对清单：将长思考推理模型或多路采样推向生产流量前的 8 项必检硬门禁**
>
> - **无偏估计参数齐全**。离线汇报 `Pass@k` 时，确认已固定大样本池 $`n \ge 2k`$ （推荐 $`n = 64`$ ）运行 Codex 连乘无偏式，并随表注明温度、`top_p` 与 `top_k`[[4]](https://arxiv.org/abs/2107.03374)[[5]](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py)。
> - **覆盖与选中剪刀差核验**。开启并行多路采样前，确认已在验证集同表比对 `Pass@k`、盲投 `Maj@k` 与验证器 `Best-of-k`，排除高频共性错解陷阱[[1]](https://arxiv.org/abs/2408.03314)[[6]](https://arxiv.org/abs/2203.11171)。
> - **严禁硬砍总长 `max_tokens`**。限制思考开销时，绝不靠调小通用 `max_tokens` 截出未闭合空答，统一改用 `reasoning_effort` 配预留缓冲区的 `</think>` 强制注入[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.19393)。
> - **截断空答留在总分母**。统计任何预算档位的准确率时，所有因超限截断、格式破损或超时未吐出合法答案的样本一律留在总分母中记 0 分。
> - **弹性分档与非对称路由兜底**。混合流量入口为简单请求开通 `enable_thinking=False` 零思考快道，对分类置信度不足的边界样本强制向上兜底至 `medium` 档[[7]](https://arxiv.org/abs/2412.21187)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
> - **跨轮思考块分场景治理**。普通多轮对话网关剥离全部旧轮次 `<think>` 草稿防上下文膨胀；长程多步工具 Agent 显式开启 `preserve_thinking` 并避开过浅的 `low` 档防报错返工[[2]](https://arxiv.org/abs/2501.12948)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
> - **三段式延迟与账单打点**。可观测大盘将生成词拆为 `N_think` 与 `N_ans` 独立计账，同时监控引擎 `TTFT` 与用户感知首字答案延迟 `T_first_ans`[[13]](https://openai.com/index/learning-to-reason-with-llms/)。
> - **混合架构双池容量预留**。部署案例模型或对照模型开启并发采样与长思考前，分别核算 `GDN / KDA` 定长状态池并发上限与分页全局 KV 池余量[[3]](https://arxiv.org/abs/2309.06180)[[8]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[12]](https://arxiv.org/abs/2607.24653)。

### 5.2 自测题与参考解析

请合上正文，独立手算以下 5 道涵盖无偏估计、投票盲区、三代架构显存与 Agent 耗时对账的毕业自测题：

**自测 1（Codex 无偏 `Pass@k` 手算与插件式低估误差）**。对某道算法修复题用 `T = 1.0` 独立采样 `n = 6` 条候选补丁，沙箱单测有 `c = 2` 条全部通过。求无偏估计值 `Pass@3`，并算出有偏式 $`1 - (1 - c/n)^3`$ 低估了多少个百分点。

**参考解析**：错解共 `n - c = 4` 条。从 4 条错解中不放回取 3 条有 `4` 种，从 6 条总样本中取 3 条有 `20` 种，代入无偏式得 `1 - 4/20 = 0.800`（`80.0%`）。误用有偏插件式得 $`1 - (2/3)^3 \approx 70.37\%`$ ，向下低估了 `9.63` 个百分点。

**自测 2（共性认知陷阱下的 `Maj@3` 倒退手算）**。某道概念题真解为 A，单次分布为 `P(A)=0.30, P(B)=0.60, P(C)=0.10`（B 为高频陷阱错解）。求采样 `k = 3` 路时的 `Pass@3` 与众数投票 `Maj@3`（三票互异按 `1/3` 抽签）。

**参考解析**：覆盖率满足 `Pass@3 = 1 - 0.70^3 = 65.7%`。投票端 A 拿 3 票或 2 票独赢的概率为 `0.027 + 0.189 = 0.216`；三票互异共 6 种排列，平局概率为 `6 × 0.018 = 0.108`，A 分得 `0.036`。合计 `Maj@3 = 25.2%`，不仅低于覆盖上限，还比单次直出的 `30.0%` 倒退了 `4.8` 个百分点。

**自测 3（隐藏思考链的延迟与 1:3 目录价拆账）**。某云服务按典型目录价（输入 `1 元/百万词`、输出 `3 元/百万词`）计费，实测预填 `0.12 s`，单步 `5.0 ms`。请求输入 `2,000` 词，后台思考 `6,000` 词后输出 `200` 词结论。求首字答案延迟、总耗时及隐藏思考费占比。

**参考解析**：首字答案等待 `0.12 + 6000 × 0.005 = 30.12 s`，端到端总耗时 `31.12 s`。费用端输入花 `0.0020 元`，思考花 `0.0180 元`，可见结论花 `0.0006 元`；整单共 `0.0206 元`，隐藏思考占整单费用的 `87.38%`。

**自测 4（16K 深度思考下纯 GQA 与混合架构显存精算）**。单条排障请求输入 `2,384` 词、思考 `13,600` 词、答案 `400` 词（峰值总长 `16,384` 词）。求纯 GQA（`256 KiB/词`）与混合架构（定长态 `144 MiB` 加全局 GQA `64 KiB/词`）的单请求峰值显存。

**参考解析**：纯 GQA 线性增长，占 `16384 × 256 / 1024 = 4,096.0 MiB`（`4.0 GiB`）。混合架构全局 KV 占 `1,024.0 MiB`，加固定 `144.0 MiB` GDN 状态合计仅 `1,168.0 MiB`，单条长链节省显存 `71.5%`。

**自测 5（长程 Agent 盲切 `low` 档返工耗时对账）**。某代码修复 Agent 单次工具耗时 `3.5 s`，每轮预填 `0.5 s`，单步解码 `8.0 ms`。策略甲设 `effort="low"`（每轮吐 `350` 词），连遇报错共跑 `5` 轮生成与 `4` 次工具才修好；策略乙设 `effort="medium" + preserve_thinking`（两轮共吐 `1,625` 词），跑 `2` 轮生成与 `1` 次工具即修好。求两策略总完工时间。

**参考解析**：策略甲跑 5 轮生成（共 `1,750` 词）与 4 次工具调用，总耗时为 `2.5 + 14.0 + 14.0 = 30.5 s`；策略乙跑 2 轮生成与 1 次工具调用，总耗时为 `1.0 + 13.0 + 3.5 = 17.5 s`。想得更透的策略乙完工时间快了 `13.0 s`（提速 `42.6%`）。

### 5.3 诚实清单与修订记录

**未核实与有时效的说法**：

1. 先锋架构显存线性项量化值：官方未公布详细显存规格，推断基于已披露的前缀压缩比与参数量，仅用作演示，不作为设计参考，待官方开源后以 `config.json` 为准。
2. L4 思考预算拐点词数与准确率：第 4 章读数由建模设定参数经配套确定性蒙特卡洛仿真算得，不同硬件与业务流量分布需独立压测复现。
3. 路由分类器置信度门限与误判率：属工程经验口径，部署前须用业务问题集微调并单独评测。
4. H100 集群单步 `8.0 ms` 稳态值：不含高峰期排队与碎片化抖动，线上灰度前须按峰值 QPS 压测。

**修订记录**：

| 日期 | 改了什么 |
|---|---|
| `2026-11-19` | 按全系列规范修订：章标题精简、模型名改简称、核对图中数字来源、新增诚实清单与修订记录。 |
| `2026-12-19` | 第 4 章正文与总表全面对齐 `ex02.py` 确定性蒙特卡洛仿真输出，清理模板化过渡块。 |

### 5.4 接下来的问题在哪

合上本篇，整个 L4 后训练与对齐层正式收官。但重新审视贯穿本篇的时延方程 $`T = \mathrm{TTFT} + (N_{\text{think}} + N_{\text{ans}}) \cdot t_{\text{token}}`$ ：在五章预算推演里，我们一直把引擎的预填充耗时 `0.14 s` 和每词解码耗时 `8.0 ms` 当成稳定不变的常数。

一旦百路并发流量同时涌进同一台 GPU 服务器，这一秒刚挤进来一条挂着 `100K` 跨文件代码库的请求做重度算力预填充，下一秒池子里还有几十条案例模型请求占着定长线性状态块与变长分页 KV 块逐词生成。若按最大长度静态连续预留显存，大半张 H100 都会浪费在碎片里；长输入一旦整块插队，更会把同批流式吐字的请求阻塞数百毫秒。怎样诊断请求慢在算力墙、带宽墙还是队头阻塞，又怎样用分页块表（PagedAttention）与分块混批（Chunked Prefill）管住并发队列？下一篇开启 L5 推理与服务系统层首篇 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md)。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Snell et al. Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters. ICLR / arXiv:2408.03314 (2024). [arxiv.org/abs/2408.03314](https://arxiv.org/abs/2408.03314)

[2] DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948 (2025). [arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)

[3] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP / arXiv:2309.06180 (2023). [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[4] Chen et al. Evaluating Large Language Models Trained on Code. arXiv:2107.03374 (2021). [arxiv.org/abs/2107.03374](https://arxiv.org/abs/2107.03374)

[5] OpenAI. human-eval evaluation.py (estimate_pass_at_k numerical product implementation). GitHub Official Repository. [github.com/openai/human-eval/blob/master/human_eval/evaluation.py](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py)

[6] Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR / arXiv:2203.11171 (2023). [arxiv.org/abs/2203.11171](https://arxiv.org/abs/2203.11171)

[7] Chen et al. Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs. arXiv:2412.21187 (2024). [arxiv.org/abs/2412.21187](https://arxiv.org/abs/2412.21187)

[8] Qwen Team. Qwen3.8-27B Model Card and Configuration. Hugging Face (2026). [huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

[9] Kimi Team. Scaling Reinforcement Learning with LLMs. arXiv:2501.12599 (2025). [arxiv.org/abs/2501.12599](https://arxiv.org/abs/2501.12599)

[10] Muennighoff et al. s1: Simple test-time scaling. arXiv:2501.19393 (2025). [arxiv.org/abs/2501.19393](https://arxiv.org/abs/2501.19393)

[11] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388 (2025). [arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

[12] Kimi Team. Open Frontier Intelligence. arXiv:2607.24653 (2026). [arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

[13] OpenAI. Learning to Reason with LLMs (Test-Time RL and Reasoning Token Scaling). OpenAI Technical Blog (2024). [openai.com/index/learning-to-reason-with-llms/](https://openai.com/index/learning-to-reason-with-llms/)

[14] Wei et al. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS / arXiv:2201.11903 (2022). [arxiv.org/abs/2201.11903](https://arxiv.org/abs/2201.11903)

[15] Lightman et al. Let's Verify Step by Step. ICLR / arXiv:2305.20050 (2023). [arxiv.org/abs/2305.20050](https://arxiv.org/abs/2305.20050)

[16] Qwen Team. Qwen3.8-Flash Technical Report. GitHub (2026). [github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)

[17] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024). [arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

---

本章代码：[`18-test-time-compute/`](../18-test-time-compute/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/18-test-time-compute.ipynb) · 上一章：[ZTL-17｜后训练｜先验证奖励再训练](./17-verifiable-reward.md) · [目录](./README.md) · 下一章：[ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md)
