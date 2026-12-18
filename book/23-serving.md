# ZTL-23｜系统｜把模型部署成服务

> **核心命题**：生产级大模型服务必须以双端 P99 SLO 约束下的有效吞吐（Goodput）统领架构。系统靠三探针解耦与快失败限流防止高负载雪崩；网关靠前缀感知路由配 `RadixAttention` 与间隔状态检查点省去七成重复预填；最后结合 Mooncake 式预填解码物理分离消除阶段互抢，将硬件时租折算为每百万词元的竞争底价。
>
> **使用方式与先修要求**：本篇位居 L5 推理与服务系统层第五站。阅读前建议先熟悉两栏缓存账与键值压缩（第 06、08 篇）、思考预算治理（第 18 篇）、分页调度与量化账单（第 19、21 篇）及无损投机解码（[ZTL-22｜系统｜让草稿减少解码开销](./22-speculative.md)）。全篇跟踪一套日均百亿词调用的企业编程助手集群：以 `Qwen3.8-27B`（案例 P 池）为主轴并对照 `DeepSeek-V3/V4`（案例 D 池）与 `Kimi K3`。业务流量前提（均入 `16K` / 均出 `500`、高峰 `10.5 req/s`、前缀命中率 `12.5% -> 78.4%`、潮汐系数 `0.55`）为建模设定参数，洪峰背压 Goodput、跨机 RDMA 耗时、`3P5D` 容量与百万词成本均由配套确定性仿真与 Roofline 求解器实算给出。
>
> **动手实践**：第 2 章内嵌 Kubernetes 三探针契约，以及流式断连回收配 `HTTP 429` 背压的离散事件仿真器；第 4 章交付跨机 `xPyD` 配比、多代架构 RDMA 搬运耗时及百万词元成本求解脚本。

**主线位置**：上一篇 [ZTL-22｜系统｜让草稿减少解码开销](./22-speculative.md) 用轻量草稿突破了单机解码带宽限制并给出批度熔断门禁。本篇将视野拉升至多副本生产集群，解决尾延迟定容、百秒冷启护航、混合架构跨轮缓存与预填解码分离成本核算；下一篇 [ZTL-24｜系统｜长上下文与混合专家怎样改变账单](./24-long-context-moe.md) 将拆解万亿混合专家（MoE）与百万长窗卸载。

## 导读 · 先给结论

- **脱离尾延迟红线的峰值裸吞吐会误导容量规划，生产定容唯一标尺是双阈值 Goodput**。闭环压测打到 98% 负载会让排队等待按 $`\rho / (1 - \rho)`$ 放大 49 倍；线上只认同时满足 `P99 TTFT` 与 `P99 TPOT` 的有效请求率，安全水位必须守在 `80%` 排队拐点左侧[[1]](https://arxiv.org/abs/2401.09670)[[2]](https://www.usenix.org/conference/osdi22/presentation/yu)。
- **百秒冷启动配短存活探针必陷重启死循环，防雪崩靠三探针解耦与快失败背压**。加载权重与录制多档 `CUDA Graph` 常需 140 秒，须由 `startupProbe` 独占护航、`readinessProbe` 校验真实预热，线上配合断连释放状态槽与 `HTTP 429` 快失败准入（配套洪峰仿真中 `MaxQ=6` 将 Goodput 从 `0.35` 护至 `18.37 req/s`）[[3]](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)[[4]](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)。
- **无状态轮询会把多副本前缀命中率压低至 $`1/N`$，混合线性层还须配间隔状态检查点**。`RadixAttention` 免除了重复预填，多实例须配缓存亲和路由聚拢流量；混合线性层原地覆写态须配间隔检查点、`Marconi` 二次准入与 `preserve_thinking` 才能不断链[[5]](https://arxiv.org/abs/2312.07104)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[7]](https://arxiv.org/abs/2607.24653)[[8]](https://arxiv.org/abs/2411.19379)。
- **预填与解码同卡混跑互相干扰，架构压缩是 Mooncake 式 PD 物理分离的前提**。`16K` 请求在旧 MHA 上传 `33.55 GB` 会阻塞 100G 网卡 `2,982.6 ms`，而在 `Qwen3.8-27B`（`1.20 GB`）与 `DeepSeek-V3`（`0.56 GB`）上经 400G RDMA 仅需 `26.7 ms` 与 `12.5 ms`[[9]](https://arxiv.org/abs/2407.00079)。
- **百万词真实成本须乘入昼夜潮汐因子，四阶改造可省去逾六成硬件账单**。按第 4 章 Roofline 求解器核算：打通 `78.4%` 亲和缓存与 `3P5D` 分离后，承载 `10.5 req/s` 高峰从 `24` 卡混部（`1.09 元/百万总词`）缩为单台 `8×H100`（`10.9 req/s`，实摊 `0.39 元/百万总词`，降本 `64.2%`），稳低于外部 API 目录价折合盈亏线 `0.455 元`[[10]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)[[11]](https://arxiv.org/abs/2412.19437)。

![以双红线有效吞吐统领全栈改造，把裸跑脚本炼成低成本词元工厂](assets/23-serving/fig-01.svg)

**与系列其他文档的分工**：前向 `2P` 算力、Roofline 脊点与两栏缓存总账见 [ZTL-06｜数学｜一张纸算清算力、显存与缩放](./06-compute-memory-scaling.md)，注意力与块压缩公式见 [ZTL-08｜模型｜把注意力写成矩阵](./08-attention.md)，思考预算治理见 [ZTL-18｜后训练｜多想一会儿是否值得](./18-test-time-compute.md)，分页调度见 [ZTL-19｜系统｜判断慢在哪，以及请求怎样排队](./19-serving-latency.md)；万亿 MoE 跨机通信与百万长窗卸载移交 [ZTL-24｜系统｜长上下文与混合专家怎样改变账单](./24-long-context-moe.md)，网关路由与 Agent 预算熔断留给 [ZTL-27｜工程｜提示、路由与工具边界](./27-prompt-routing-tools.md) 与 [ZTL-29｜工程｜Agent 的循环、记忆、权限与成本](./29-agent.md)。

## 第 1 章 · 生产容量标尺与 P99 SLO 约束

研发平台准备将内部编程助手推向生产，承接日均百亿词元的多轮代码重构与排障流量（均入 `16,000` 词仓库上下文、均出 `500` 词思考与代码补丁），主力节点采用 `8×H100 SXM5 80GiB` 运行 `Qwen3.8-27B`[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。上线前若用离线闭环脚本灌入 256 路并发把 GPU 压到 98% 满载，测出的高裸吞吐会制造严重错觉——切入同速率开环真实流量几分钟内，排队积压便会把首字等待拉爆至数秒、有效完单率腰斩[[1]](https://arxiv.org/abs/2401.09670)。

### 1.1 双维度 P99 SLO 与有效吞吐（Goodput）方程

离线跑分只管总产出，在线交互直面真人编码节奏与网关超时器，必须同时锚定两道正交的 P99 服务等级目标（SLO）[[2]](https://www.usenix.org/conference/osdi22/presentation/yu)：

- **首词延迟红线（`P99 TTFT`）**。涵盖排队等待与输入预填，多轮代码 Agent 通常要求 `P99 TTFT ≤ 500 ms`，行内补全收紧至 `250 ms` 以内[[1]](https://arxiv.org/abs/2401.09670)[[13]](https://arxiv.org/abs/2311.18677)。
- **逐词间隔红线（`P99 TPOT`）**。解码阶段相邻输出词的平均间隔，设定 `P99 TPOT ≤ 25～30 ms`（单流不低于 `33～40 tok/s`）以保证流式体验[[14]](https://arxiv.org/abs/2403.02310)。

超出任一红线或中途截断、JSON 损坏的请求消耗的卡时皆属无效开销，现代推理系统据此把**有效吞吐**（Goodput）定为唯一合法的容量标尺[[1]](https://arxiv.org/abs/2401.09670)：

```math
\mathrm{Goodput} = \frac{1}{T_{\mathrm{win}}} \sum_{i=1}^{N_{\mathrm{req}}} \mathbb{I}\!\left(\mathrm{TTFT}_i \le \tau_{\mathrm{ttft}} \land \mathrm{TPOT}_i \le \tau_{\mathrm{tpot}} \land \mathrm{Valid}_i = 1\right)
```

将达标请求率乘以每单词数即得有效词吞吐。负载一旦越过拥塞拐点，原始完单率或许仍贴近饱和极限，但队列积压会把大批请求顶破 `500 ms` 红线，真实 `Goodput` 反而陡降。

### 1.2 排队放大与定容基线

先由**利特尔法则**（Little's Law）$`L = \lambda \cdot W`$ 核算驻留并发数[[15]](https://arxiv.org/abs/2309.06180)：设单副本到达率 `5.0 req/s`、首词 `0.35 s`、输出 500 词每词 `0.020 s`，在途时长 `10.35 s`，引擎时刻挂着约 `52` 路活跃序列。纯 GQA 基线 `Qwen3-32B`（`256 KiB/tok`）跑 `16.5K` 窗口 52 路仅 KV 就要占 `219.6 GiB`[[16]](https://arxiv.org/abs/2505.09388)；换成 `Qwen3.8-27B`（48 层 GDN 定长态 `144 MiB`，16 层全局 GQA 仅 `64 KiB/tok`），单路 `16.5K` 仅占 `1.03 GiB` KV 加 `0.14 GiB` 状态，单张 80 GiB H100 装下 BF16 权重（`54 GB`）或 FP8 权重（`27 GB`）后可独立承载数十路长窗并发，小团队用单张 32 GiB `RTX 5090` 装 FP8 也能跑通低并发闭环[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。

显存装得下不代表算力队列能打满。设利用率为 $`\rho \in (0, 1)`$ 、服务均值为 $`\bar{s}`$ 、到达与服务变异系数平方为 $`c_a^2`$ 与 $`c_s^2`$ ，由 M/G/1 排队论 Kingman 近似式可得期望排队等待：

```math
W_q \approx \frac{c_a^2 + c_s^2}{2} \cdot \frac{\rho}{1 - \rho} \cdot \bar{s} \propto \frac{\rho}{1 - \rho}
```

利用率从 `0.50` 升至 `0.80` 时放大倍数仅从 `1` 增至 `4`，但顶到 `0.95` 与 `0.98` 时跃升至 `19` 倍与 `49` 倍；叠加长短请求的高方差，均值 `90 ms` 的预填在 98% 负载下即可积压出数秒等待[[1]](https://arxiv.org/abs/2401.09670)[[14]](https://arxiv.org/abs/2403.02310)。因此容量红线必须守在 `80%` 排队拐点左侧。

![利用率越过八成后排队等待按 ρ/(1−ρ) 非线性放大](assets/23-serving/fig-02.svg)

| 定容与评估维度 | 离线裸吞吐跑分（Offline Peak Throughput） | 在线有效吞吐定容（SLO-Constrained Goodput） |
|---|---|---|
| 流量发压模型 | 闭环固定并发（前单返才发后单），掩盖无界排队积压 | 开环泊松或生产轨迹回放（按 QPS 阶梯扫描拐点） |
| 延迟与质量裁决 | 零门槛：首字等 10 秒、半途截断的词元照单全收 | 双红线一票否决（`P99 TTFT ≤ 500 ms` 且 `TPOT ≤ 25～30 ms`） |
| 安全负载水位 | 盲目追求 $`\rho \to 98\%`$ 饱和压榨，放大项飙至 49 倍 | 锁定 $`\rho \le 80\%`$ 拐点左侧，留余量吸收突发尖峰 |
| 典型硬件定容基线 | 按峰值 `tok/s` 除总词量拍脑袋算卡，切流即雪崩 | 单卡 5090/H100 或多机池均按拐点 Goodput 配 N+1 |

> **工程陷阱：用闭环并发工具（固定 32 线程循环发请求）测算线上最大 QPS**。闭环工具在后端变慢时自动降速，队列永远不超过 32 条；真实用户属于开环到达，后端稍慢便无限堆积，切同速率流量几分钟即延迟飙升。必须采用开环速率压测（如 `--request-rate`）扫出 `80%` 拐点[[1]](https://arxiv.org/abs/2401.09670)[[17]](https://github.com/vllm-project/production-stack)。

## 第 2 章 · 冷启与准入控制

划定容量红线后，服务发布上 Kubernetes 首日便可能遭遇调度故障：若直接套用普通微服务的短存活探针（初等 15 秒、每 15 秒探测、失败 3 次强杀），冷启动长达百秒的推理容器会在第 `60` 秒收到 `SIGKILL`，陷入无限 `CrashLoopBackOff`[[4]](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)[[17]](https://github.com/vllm-project/production-stack)。

### 2.1 冷启动三慢账单与 Kubernetes 三探针职责解耦

普通微服务百毫秒即可监听端口，大模型推理实例则是百秒级重状态服务。单容器约 `140 秒` 冷启动包含三笔刚性开销[[3]](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)[[18]](https://docs.sglang.ai/)：

- **拉取与映射海量权重（约 45 秒）**：从共享存储读入几十至数百 GB 权重并校验切分至各卡 HBM3。
- **建池与编译融合算子（约 40 秒）**：建立跨卡 NCCL 环、划分分页 KV 池与定长线性状态池，编译定制 Triton / CUTLASS 内核[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[19]](https://vllm.ai/blog/2026-07-27-k3)。
- **录制多档 `CUDA Graph` 计算图（约 55 秒）**：解码期矩阵很小，Python 逐层发射微内核的主机开销常超 GPU 计算，须预先按多档批大小录制静态图[[3]](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)[[19]](https://vllm.ai/blog/2026-07-27-k3)。

生产编排必须把三类探针职责拆清[[4]](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)[[17]](https://github.com/vllm-project/production-stack)：由 `startupProbe` 独占兜底冷启动（容忍总窗不少于冷启时长的 `1.5` 倍，如 `5s × 45 = 225s`，绿灯前冻结其余探针）；`readinessProbe` 确认真实预热通过后才返 `200` 接入网关；`livenessProbe` 配 60 秒宽窗口仅抓掉卡或 NCCL 死锁；缩容时借 `preStop` 先摘流，等在途响应吐完末词再退出。

### 2.2 流式断连即时回收与 HTTP 429 快失败背压防雪崩

运行期还潜伏两类损耗：一是 SSE 流式输出时用户中途点停，若反向代理 Nginx 开启默认缓冲未透传断开信号，GPU 会继续算完余下废单，在混合架构上还会长期霸占每路 `144 MiB`（GDN）或 `207 MiB`（KDA）的定长状态槽[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[7]](https://arxiv.org/abs/2607.24653)[[15]](https://arxiv.org/abs/2309.06180)[[18]](https://docs.sglang.ai/)，因此网关必须设 `proxy_buffering off` 并在断连时立刻触发 `abort_request`；二是 2 倍流量突刺下的无界排队雪崩，一旦单副本队列触达上限 `MaxQ`，网关须在 `2 ms` 内快返 `HTTP 429` 引导上游退避或切备用池，保住已准入请求的 SLA。

![三探针解耦救活百秒冷启动，队列硬上限配 429 阻断超时雪崩](assets/23-serving/fig-03.svg)

*生产级 Qwen3.8-27B 容器启动参数与 Kubernetes 三探针解耦配置契约*

```yaml
command: ["python3", "-m", "sglang.launch_server"]
args:
  - "--model-path=/models/Qwen3.8-27B"
  - "--tp-size=1"                  # 单卡 H100 独立闭环（跨卡池按需设 TP）
  - "--mem-fraction-static=0.88"
  - "--chunked-prefill-size=4096"
  - "--max-running-requests=32"    # 硬锁活跃并发槽，防混合状态池溢出
startupProbe:                      # 独占护航 140s 冷启动：5s × 45 = 225s (> 1.5x)
  httpGet: { path: /health_generate, port: 8000 }
  periodSeconds: 5
  failureThreshold: 45
readinessProbe:                    # 真实生成预热通过后才挂入网关接流
  httpGet: { path: /health, port: 8000 }
  periodSeconds: 5
  failureThreshold: 2
livenessProbe:                     # 60s 宽窗口仅抓掉卡与真死锁，绝不误杀长预填
  httpGet: { path: /health, port: 8000 }
  periodSeconds: 15
  timeoutSeconds: 5
  failureThreshold: 4
```

核对这份 YAML 契约，最关键的设计在于把探测路径拆成了两档。`startupProbe` 故意指向重度接口 `/health_generate`，强迫容器在挂载流量前跑完一次真实的单步生成，把 Triton 算子编译与静态图激活全部留在冷启动保护窗（`225 s`）内消化。待进入日常服务期后，`livenessProbe` 则切回零推理开销的轻量级 `/health` 并留出 `60 s` 容忍度，防止某次超长分块预填抖动引发误杀重启。接着再用一段离散事件脚本验证运行期背压与断连回收：

*仿真 24 QPS 突发洪峰下无界排队傻跑 vs 队列上限快返 429 配断连即回收的 Goodput 差距*

```python
import math, random

def sim_serving_guard(qps: float, max_q: int, abort_on_disc: bool, seed: int = 42, horizon: float = 300.0):
    rng = random.Random(seed)
    t, busy_until, q = 0.0, 0.0, []
    ok, slo_viol, rej_429, saved_ms = 0, 0, 0, 0.0
    while t < horizon:
        t += rng.expovariate(qps)
        q = [ft for ft in q if ft > t]
        if len(q) >= max_q:          # 队列触顶：2ms 内快返 HTTP 429 阻断积压传染
            rej_429 += 1
            continue
        svc = rng.lognormvariate(math.log(0.046), 0.42)
        client_cancelled = (rng.random() < 0.08)   # 8% 请求中途由用户主动断连
        eff_svc = svc * 0.25 if (client_cancelled and abort_on_disc) else svc
        if client_cancelled and abort_on_disc:
            saved_ms += (svc - eff_svc) * 1e3
        start = max(t, busy_until)
        ttft = (start - t) + eff_svc
        busy_until = start + eff_svc
        q.append(busy_until)
        if not client_cancelled:
            ok += int(ttft <= 0.50)  # 严核 P99 TTFT <= 500ms 红线
            slo_viol += int(ttft > 0.50)
    return round(ok / horizon, 2), round(slo_viol / horizon, 2), round(rej_429 / horizon, 2), round(saved_ms / 1e3, 1)

print("=== Scenario 1: Unbounded Queue ===")
r1 = sim_serving_guard(24.0, max_q=9999, abort_on_disc=False)
print("无界队列+断连傻跑:", r1)
print("=== Scenario 2: MaxQ=6 + Early Abort ===")
r2 = sim_serving_guard(24.0, max_q=6, abort_on_disc=True)
print("MaxQ=6 +断连即回收:", r2)
```

*输出*

```text
=== Scenario 1: Unbounded Queue ===
无界队列+断连傻跑: (0.35, 21.72, 0.0, 0.0)
=== Scenario 2: MaxQ=6 + Early Abort ===
MaxQ=6 +断连即回收: (18.37, 0.0, 3.87, 16.6)
```

在这段 300 秒洪峰离散事件仿真中，`24.0 req/s`（超载两成）下无界队列任由积压蔓延，每秒高达 `21.72` 条请求突破 `500 ms` 红线作废，真实 `Goodput` 跌剩 `0.35 req/s`；开启 `MaxQ = 6` 快返 `HTTP 429` 并联动断连回收后，网关每秒快拒 `3.87` 条溢出单、追回 `16.6 秒` 废单卡时，将已准入请求的达标吞吐稳护在 `18.37 req/s`（提升逾 `52` 倍）。

> **工程陷阱：为省掉 55 秒冷启动，在线上参数里加 `--enforce-eager` 强关 `CUDA Graph`**。关掉图捕获后每吐一词都要由 CPU 逐层下发数百个微算子，主机发射沦为瓶颈，导致并发 `TPOT` 恶化且 GPU 利用率锯齿抖动。线上必须常开 `CUDA Graph`，靠编译缓存卷与 `startupProbe` 吸收启动耗时[[3]](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)[[19]](https://vllm.ai/blog/2026-07-27-k3)。

## 第 3 章 · 前缀缓存与亲和路由

高可用护栏配齐后，多副本集群常面临另一处隐性浪费：每轮 `16K` 输入里有 `13K` 是固定仓库树，但 8 个副本的前缀缓存命中率却跌至 `12.5%`。根源有两处：网关层无状态轮询把同一会话的连续调用打散到了 8 张隔离副本，协议层拼接请求时又剥离了上一轮 `<think>` 块，切断了混合线性层的状态链[[5]](https://arxiv.org/abs/2312.07104)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

### 3.1 基数树复用（RadixAttention）与网关缓存亲和路由

因果模型满足单向前缀不变性，输入总长 $`L_{\mathrm{in}}`$ 、命中比例 $`h`$ 时，线性投影与前馈层预填算力从 $`2 P L_{\mathrm{in}}`$ 降至 $`2 P (1 - h) L_{\mathrm{in}}`$ [[3]](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)[[5]](https://arxiv.org/abs/2312.07104)。在 `16K` 输入含 `13K` 公共前缀的场景下，将命中率从 `12.5%` 拉升到 `78.4%`，每轮实算词数从 `14,000` 词减至 `3,456` 词，预填算力下降约四分之三。

SGLang 的 `RadixAttention` 在分页池上以压缩前缀基数树按 LRU 复用历史键值页[[5]](https://arxiv.org/abs/2312.07104)；但多副本无状态轮询会把续轮落回原卡的概率压低至 $`1 / N`$ [[17]](https://github.com/vllm-project/production-stack)[[18]](https://docs.sglang.ai/)。升级网关为**缓存感知亲和路由器**，在内存维护各副本的轻量前缀树，按匹配深度与队列水位联合打分：

```math
j^{\star} = \arg\max_{j \in \{1,\dots,N\}} \left( \alpha \cdot \frac{L_{\mathrm{match}}(x, \mathcal{T}_j)}{L_{\mathrm{in}}} - \beta \cdot \frac{Q_j}{Q_{\max}} \right)
```

取典型权重 $`\alpha = 1.0, \beta = 0.6`$ ：持有 `80%` 仓库前缀的副本正向亲和分 `+0.80`，队列未满时优先粘滞命中热缓存；一旦热门仓库突发并发顶满队列，负载惩罚自动把溢出流量平滑导向轻载副本。

### 3.2 间隔检查点与二次准入

纯 GQA / MLA 的分页块可在任意页边界零成本分叉，但 `Qwen3.8-27B`（GDN）与 `Kimi K3`（KDA）的线性状态矩阵每步原地覆写，无法按每 16 词克隆百兆全量快照[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[7]](https://arxiv.org/abs/2607.24653)[[20]](https://arxiv.org/abs/2606.19348)：

```math
S_t = (I - \beta_t k_t k_t^\top)\mathrm{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top
```

生产引擎对混合线性架构采用**间隔状态检查点配二次准入**：仅每隔固定跨度（如 4K 词）及每轮末尾存一份快照，分叉时回退最近祖先检查点并快进重演差量词；叠加 `Marconi` 选择性准入，首见前缀只记轻量哈希、第二次共享时才落盘百兆快照，省去逾七成一次性快照[[8]](https://arxiv.org/abs/2411.19379)[[19]](https://vllm.ai/blog/2026-07-27-k3)；在 `Qwen3.8-27B` 多轮 Agent 中还须开启 `preserve_thinking=true` 保留历史 `<think>` 块，确保下一轮工具回执精准续接轮末检查点[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。对混合 CSA 与 HCA 的 `DeepSeek-V4`，按本篇推断引擎需将压缩块与近期未压缩词分池管理并在驱逐与分叉时保证跨池对齐（具体实现以官方为准）[[20]](https://arxiv.org/abs/2606.19348)。

![亲和路由破除轮询散落魔咒，间隔检查点打通混合架构跨轮复用](assets/23-serving/fig-04.svg)

| 架构或路由层级 | 跨轮缓存核心痛点 | 生产级引擎与网关解法 | 量化收益与上线必配开关 |
|---|---|---|---|
| 多副本网关路由层 | 无状态轮询将会话撒向 $`N`$ 卡，命中跌向 $`1/N`$ | 轻量前缀树匹配分减队列水位惩罚联合路由 | 8 副本命中率设定从 `12.5%` 拉回 `78.4%` |
| 纯 GQA / 纯 MLA | 页表碎片与主机二级回填带宽开销 | 标准 `RadixAttention` 逐页分叉 + `HiCache` | 任意 16 词页边界零成本共享只读页[[5]](https://arxiv.org/abs/2312.07104) |
| `Qwen3.8-27B` / `Kimi K3` | GDN / KDA 定长态原地覆写，删思考即断链 | 间隔状态检查点 + `Marconi` 二次准入 | Agent 必开 `preserve_thinking=true`[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[8]](https://arxiv.org/abs/2411.19379) |
| `DeepSeek-V4` | 压缩块与近期词分池存放，状态易失步（推断） | 跨池原子驱逐与状态对齐校验 | 百万长窗下各池状态一致[[20]](https://arxiv.org/abs/2606.19348) |

> **工程陷阱：在 System Prompt 顶部塞入秒级时间戳，或在多步 Agent 中每轮剥离旧 `<think>` 块**。前缀匹配依赖逐字节一致，顶部变一字后续全作废，删掉旧 `<think>` 会废掉轮末 GDN 检查点，令命中率跌破 `15%`。必须严守“静态置顶、动态置底”，并保留跨轮思考前缀[[5]](https://arxiv.org/abs/2312.07104)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

## 第 4 章 · PD 分离与成本核算

即便缓存命中率拉上近八成，同节点混部下预填与解码的资源冲突仍在[[1]](https://arxiv.org/abs/2401.09670)[[13]](https://arxiv.org/abs/2311.18677)：Prefill 吃算力、适合中小 TP，Decode 吃显存带宽、靠大并发摊薄权重读取；同卡混跑时长预填块插队会挤压解码批、拉高 `TPOT` 毛刺[[11]](https://arxiv.org/abs/2412.19437)[[14]](https://arxiv.org/abs/2403.02310)。

### 4.1 PD 物理分离与架构压缩决定的 RDMA 生死线

`DistServe`、`Splitwise` 与 `Mooncake` 将集群拆为独立的 Prefill 算力池（P 池）与 Decode 带宽池（D 池），按 `xPyD` 比例配卡；P 池算完增量预填后经 `Mooncake` 或 `vLLM NIXL` 通过 RDMA / NVLink 逐层异步把键值与末尾状态推入 D 池[[1]](https://arxiv.org/abs/2401.09670)[[9]](https://arxiv.org/abs/2407.00079)[[13]](https://arxiv.org/abs/2311.18677)[[21]](https://docs.vllm.ai/en/latest/features/disagg_prefill.html)。**模型键值压缩率直接决定跨机 PD 分离的可行性**：

```math
T_{\mathrm{xfer}} = \frac{L_{\mathrm{xfer}} \cdot b_{\mathrm{KV}} + B_{\mathrm{state}}}{B_{\mathrm{RDMA}}}
```

按下方求解器在 100G / 400G RoCEv2（取 90% 有效载荷带宽）上对比 `16K` 迁移耗时：

- **旧 64 层纯 MHA（`2.0 MiB/tok`）**：`16,000` 词键值高达 `33.55 GB`，100G 网耗时 `2,982.62 ms`，跨机分离失效。
- **`Qwen3.8-27B`（`64 KiB/tok` 加 48 层 GDN 定长态 `151.0 MB`）**：总载荷 `1,199.58 MB`，400G RDMA 仅需 `26.66 ms`，逐层流水重叠后暴露延迟不足 `4 ms`[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- **`DeepSeek-V3`（61 层 MLA，FP8 KV `34.3 KiB/tok`）**：总载荷 `562.18 MB`，400G RDMA 仅耗 `12.49 ms`[[9]](https://arxiv.org/abs/2407.00079)[[11]](https://arxiv.org/abs/2412.19437)。
- **`DeepSeek-V4`（CSA 与 HCA 混合压缩注意力）**：官方报告百万上下文下 `V4-Pro` 的键值缓存仅为 `V3.2` 的 `10%`，跨机传输更难成为瓶颈[[20]](https://arxiv.org/abs/2606.19348)。

![架构极致压缩扫清跨机传输障碍，Mooncake 式 PD 分离压穿单价底线](assets/23-serving/fig-05.svg)

### 4.2 真实成本与目录价

核算每百万达标词元的硬件底价时，必须将**昼夜潮汐因子** $`\eta_{\mathrm{traffic}}`$ （研发流量的波峰波谷使包月卡池全天均载约 `0.55`）乘入分母：

```math
\mathrm{Cost}_{1\mathrm{M}} = \frac{C_{\mathrm{GPU\text{-}hr}} \times (N_P + N_D)}{\mathrm{Goodput}_{\mathrm{tok/s}} \times 3600 \times \eta_{\mathrm{traffic}}} \times 10^6
```

以 `Qwen3.8-Flash` 目录价（未命中输入 `1 元`、输出 `3 元`、缓存命中输入 `0.2 元` 每百万词）为标尺[[10]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)[[11]](https://arxiv.org/abs/2412.19437)：每轮 `16,500` 总词中 `12,500` 词命中（`0.0025 元`）、`3,500` 词新增（`0.0035 元`）、`500` 词输出（`0.0015 元`），合计 `0.0075 元/次`，折合外部 API 盈亏基准线 `0.455 元/百万总词`。下面用 H100 Roofline 与 PD 分离容量求解器端到端反推单卡能力与 `V0` / `V3` 实摊成本（`H100` 卡时 `$2.40/h`、汇率 `7.20`、`eta = 0.55`）：

| 服务架构与经济维度 | 同节点混部（Colocated + Chunked Prefill） | 预填-解码物理分离（Mooncake / xPyD） |
|---|---|---|
| TTFT 与 TPOT 耦合度 | 强耦合：长单增量预填块周期性挤压解码批 | 物理解耦：P 池攻首字（`219 ms`），D 池稳守 `24.8 ms` 吐字 |
| 并行策略与硬件选配 | 共用同一套 `TP` 与卡型，算力与带宽互迁就 | 异构寻优：P 池配中 TP 算力卡，D 池配大并发广域 EP |
| 跨节点网络硬门槛 | 极低：副本间无状态交换，普通以太网即可 | 依赖高速互联与键值压缩实现毫秒级传输 |
| 严苛 SLO 下百万词成本 | 受混部串扰制约单卡仅 `0.48 r/s`，24 卡实摊 `1.09 元` | 8 卡 `3P5D` 达 `10.9 r/s`，实摊 `0.39 元`（省 `64.2%`） |

*四代架构 16K 跨机 RDMA 传输耗时、xPyD 配比及含潮汐因子百万词元真实成本核算器*

```python
import math

# 1. 四代架构 16K 上下文跨机 RDMA 载荷与线速传输耗时
MODELS = [
    ("Legacy-MHA (2MiB/tok)",     2097152,   0.0, 100.0),
    ("Qwen3.8-27B (64KiB+GDN)",     65536, 151.0, 400.0),
    ("DeepSeek-V3 (FP8 MLA)",       35136,   0.0, 400.0),
]
rdma_ms_map = {}
for name, b_kv, state_mb, nic_gbps in MODELS:
    L = 16000
    payload_mb = (L * b_kv) / 1e6 + state_mb
    bw_mbs = (nic_gbps / 8.0) * 0.90 * 1e3          # 90% RDMA 有效载荷带宽 (MB/s)
    t_ms = payload_mb / bw_mbs * 1e3
    rdma_ms_map[name] = t_ms
    print(f"{name:26s} | 载荷:{payload_mb:8.2f} MB | {nic_gbps:3.0f}G耗时:{t_ms:7.2f} ms")

# 2. H100 SXM5 Roofline + PD 分离容量求解器（Qwen3.8-27B FP8 权重 + 64 KiB/词 KV + 151 MB GDN 态）
F_EFF = 1979e12 * 0.45              # H100 FP8 Tensor Core 有效算力 (45% MFU -> 890.6 TFLOPS)
BW_EFF = 3.35e12 * 0.85             # H100 HBM3 有效带宽 (85% -> 2.8475 TB/s)
P_W, W_BYTES = 27.0e9, 27.0e9       # 27B 参数，FP8 权重 27 GB
POOL_B = 48.0 * (1024 ** 3)         # 80 GiB H100 扣权重与激活缓冲后可用缓存池 48 GiB
KV_TOK, GDN_B = 65536, 151.0e6      # 64 KiB/词 KV + 151 MB FP32 GDN 末尾状态
L_IN, L_OUT = 16000, 500
TOK_REQ, TARGET_QPS = L_IN + L_OUT, 10.5
TPOT_SLO, RHO_KNEE = 0.025, 0.85    # TPOT <= 25ms 红线；85% 拐点稳态利用率
C_GPU_HR, ETA, FX = 2.40, 0.55, 7.20
FLOP_PER_TOK = 2.0 * P_W + 4.0 * 16 * 3072 * (L_IN / 2.0)  # 线性层 + 16层 GQA 注意力

def solve_prefill_rps(hit_rate: float, rdma_ms: float = 0.0, rho: float = RHO_KNEE) -> tuple[float, float]:
    l_eff = L_IN * (1.0 - hit_rate)
    t_comp = (l_eff * FLOP_PER_TOK) / F_EFF
    t_comm = (rdma_ms / 1e3) / 8.0   # 逐层计算与 RDMA 流水重叠，仅余 1/8 尾延迟
    t_p = t_comp + t_comm
    return rho / t_p, t_p

def solve_decode_rps(tpot_slo_s: float = TPOT_SLO, rho: float = RHO_KNEE) -> tuple[float, int, float]:
    l_avg = L_IN + L_OUT / 2.0
    per_req_mem = (L_IN + L_OUT) * KV_TOK + GDN_B
    per_req_read = l_avg * KV_TOK + 2.0 * GDN_B
    b_mem = int((POOL_B * 0.88) // per_req_mem)
    b_slo = int(max(1, (tpot_slo_s * BW_EFF - W_BYTES) // per_req_read))
    b_opt = min(b_mem, b_slo)
    t_step = (W_BYTES + b_opt * per_req_read) / BW_EFF
    return rho * b_opt / (L_OUT * t_step), b_opt, t_step

def calc_cost_1m(n_gpu: int, goodput_rps: float) -> tuple[float, float]:
    usd = (C_GPU_HR * n_gpu) / (goodput_rps * TOK_REQ * 3600.0 * ETA) * 1e6
    return round(usd, 3), round(usd * FX, 2)

# V0 改造前：无状态轮询混部（前缀命中率 12.5%，预填与解码同卡串扰使有效解码批折半）
_, t_p0 = solve_prefill_rps(hit_rate=0.125, rdma_ms=0.0, rho=1.0)
_, b_d0, t_s0 = solve_decode_rps(tpot_slo_s=TPOT_SLO, rho=1.0)
t_d0_per_req = (L_OUT * t_s0) / max(1, b_d0 // 2)  # 混部下分块预填挤压解码批，单卡时间按串行预算叠加
r_col_gpu = 0.80 / (t_p0 + t_d0_per_req)           # 80% 拐点利用率下每卡稳态 Goodput
n_gpu_v0 = math.ceil(TARGET_QPS / (8 * r_col_gpu)) * 8
rps_v0 = n_gpu_v0 * r_col_gpu

# V3 改造后：前缀亲和路由（命中率 78.4%）+ 8 卡节点最优 xP:yD 枚举求解
t_rdma_qwen = rdma_ms_map["Qwen3.8-27B (64KiB+GDN)"]
r_p3, t_p3 = solve_prefill_rps(hit_rate=0.784, rdma_ms=t_rdma_qwen)
r_d3, b_d3, t_s3 = solve_decode_rps()
best_np, best_nd, rps_v3 = max(
    ((np_, 8 - np_, min(np_ * r_p3, (8 - np_) * r_d3)) for np_ in range(1, 8)),
    key=lambda x: x[2],
)

print(f"单卡能力推导: V0混部={r_col_gpu:.2f} r/s/卡 | V3分离 P={r_p3:.2f} r/s (t_p={t_p3*1e3:.0f}ms), "
      f"D={r_d3:.2f} r/s (B={b_d3}, TPOT={t_s3*1e3:.1f}ms)")
print(f"V0 改造前 ({n_gpu_v0:2d}卡混部, {rps_v0:4.1f}r/s): {calc_cost_1m(n_gpu_v0, rps_v0)}")
print(f"V3 改造后 ({best_np}P{best_nd}D共8卡,{rps_v3:4.1f}r/s): {calc_cost_1m(8, rps_v3)}")
```

*输出*

```text
Legacy-MHA (2MiB/tok)      | 载荷:33554.43 MB | 100G耗时:2982.62 ms
Qwen3.8-27B (64KiB+GDN)    | 载荷: 1199.58 MB | 400G耗时:  26.66 ms
DeepSeek-V3 (FP8 MLA)      | 载荷:  562.18 MB | 400G耗时:  12.49 ms
单卡能力推导: V0混部=0.48 r/s/卡 | V3分离 P=3.88 r/s (t_p=219ms), D=2.19 r/s (B=32, TPOT=24.8ms)
V0 改造前 (24卡混部, 11.6r/s): (0.152, 1.09)
V3 改造后 (3P5D共8卡,10.9r/s): (0.054, 0.39)
```

逐段复核这份核算脚本，`bw_mbs` 变量赋值 `(nic_gbps / 8.0) * 0.90 * 1e3` 扣除了 RoCEv2 报头与流控开销，按 90% 有效载荷折算真实线速（400G 网卡实得 `45,000 MB/s`）。注意 `Qwen3.8-27B` 一行在键值之外单独加上了 `151.0 MB` 的 GDN 末尾定长态（十进制口径），总载荷约 `1.20 GB`，经 400G RDMA 仅需 `26.66 ms`。借逐层计算与传输流水重叠后，用户侧感知的首字额外延迟不足 `4 ms`。

下半段由 H100 Roofline 方程与 `TPOT ≤ 25 ms` 约束端到端反推单卡吞吐，并把昼夜潮汐系数 `eta = 0.55` 刚性计入分母：改造前 `V0`（命中率 `12.5%`、混部串扰）每卡稳态仅 `0.48 req/s`（每 8 卡节点 `3.84 req/s`），须堆满 `24` 卡才扛住 `10.5 req/s` 峰顶（`11.6 req/s`），实摊 `1.09 元/百万总词`；打通 `78.4%` 亲和缓存与 PD 分离后，单卡推导得 `P = 3.88 r/s`（`t_p = 219 ms`）、`D = 2.19 r/s`（`B = 32`、`TPOT = 24.8 ms`），8 卡节点枚举最优配比恰为 `3P5D`（`10.9 req/s`），实摊压至 `0.39 元/百万总词`，净省 `64.2%` 硬件支出并退租 16 张卡。

> **工程陷阱：按峰值 24 小时满载（设 $`\eta_{\mathrm{traffic}} = 1.0`$ ）测算自建 ROI 并立项买卡**。内部业务存在昼夜与周末波谷，夜间闲置 GPU 照样计提折旧与电费，满载口径会让纸面成本低估近一倍。立项必须代入真实潮汐因子 $`[0.45, 0.60]`$ ，或夜间切给离线评测与蒸馏任务[[11]](https://arxiv.org/abs/2412.19437)[[12]](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)。

## 第 5 章 · 生产推理服务总账、核对清单与自测

本章归档编程助手集群从 `V0` 到 `V3` 的四笔账（数据严格对齐第 2、4 章离散事件与 Roofline 求解器输出；下图为同期演进示意）、8 项上线门禁与 5 道自测题[[1]](https://arxiv.org/abs/2401.09670)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[9]](https://arxiv.org/abs/2407.00079)。

### 5.1 四笔账定案总表

![四阶改造让八卡集群有效吞吐翻三倍，百万词元成本直降七成扭亏为盈](assets/23-serving/fig-06.svg)

| 四笔账核验维度 | V0 初始裸奔态（轮询混部） | V3 生产终态（亲和 + `3P5D`） | 线上固化配置与监控留证字段 |
|---|---|---|---|
| 效果与可用性账 | 冷启 60s 误杀重启；24 QPS 洪峰 Goodput 跌剩 `0.35 req/s` | 225s 冷启零误杀；`MaxQ=6` 洪峰护住 `18.37 req/s`（零违约） | 三探针 YAML + `MaxQ=6` 快返 `429` 告警 |
| 时延与吞吐账 | 单卡 `0.48 req/s`（8 卡节点 `3.84 req/s`） | 单台 8 卡 `10.9 req/s`（P 池 `t_p=219 ms`，D 池 `TPOT=24.8 ms`） | 开环压测归档与 `e2e_ttft` / `tpot` 分位线 |
| 显存与缓存账 | 命中率 `12.5%`；断连废单占满 GDN 槽 | 命中率 `78.4%`；轮末检查点零重算续接，断连追回 `16.6 s` 卡时 | `preserve_thinking=true` + 断连 `abort` 计数 |
| 百万词成本账 | 需 24 卡（`11.6 req/s`），实摊 `1.09 元/M总词`（亏损） | 8 卡独立承载，实摊 `0.39 元/M总词`（低于 `0.455 元` 盈亏线） | 退租 16 卡降本 `64.2%` |

> **上线核对清单：把大模型推理引擎切入生产网关前的 8 项硬门禁**
>
> - **开环双红线 Goodput 定容**。压测采用开环泊松或轨迹回放，卡数按同时满足 `P99 TTFT` 与 `P99 TPOT` 的 80% 拐点 Goodput 反推并留 N+1 冗余[[1]](https://arxiv.org/abs/2401.09670)。
> - **三探针职责分离免重启**。配置独占 `startupProbe`（容忍窗不少于 `1.5×` 冷启动时长），`readinessProbe` 经真实预热置绿，`preStop` 平滑摘流排空[[4]](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)。
> - **SSE 断连透传与槽位回收**。反向代理设 `proxy_buffering off`，客户端断连即刻触发 `abort`，释放 KV 页与 `GDN / KDA` 定长状态槽[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[7]](https://arxiv.org/abs/2607.24653)。
> - **有界队列与 `429` 快失败背压**。网关与引擎锁定最大队列与并发槽，突发洪峰下 `2 ms` 内快返 `HTTP 429` 配合客户端指数退避。
> - **静态置顶与跨轮思考不断链**。动态时间戳一律移至末尾，多步 Agent 跑混合线性层模型时显式开启 `preserve_thinking=true` 护住轮末检查点[[5]](https://arxiv.org/abs/2312.07104)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
> - **混合架构专属缓存规则**。`GDN / KDA` 配间隔检查点与 `Marconi` 二次准入，`DeepSeek-V4` 启用跨池原子驱逐与 128 滑窗完整性校验[[8]](https://arxiv.org/abs/2411.19379)[[20]](https://arxiv.org/abs/2606.19348)。
> - **多副本缓存亲和路由上线**。多实例集群停用无状态轮询，接入兼顾前缀匹配深度与队列水位的亲和路由器[[5]](https://arxiv.org/abs/2312.07104)。
> - **PD 分离网卡校核与潮汐对账**。跨机分离前验算每秒键值加末尾态传输带宽，财务看板乘入潮汐因子持续对标云端目录价[[9]](https://arxiv.org/abs/2407.00079)[[10]](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)。

### 5.2 自测题与参考解析

**自测 1（排队拐点与扩容卡数手算）**。某实例平均服务耗时恒定，流量从 `9.0 req/s` 涨至 `14.25 req/s` 时利用率 $`\rho`$ 从 `0.60` 升至 `0.95`。按 $`\rho / (1 - \rho)`$ 求排队等待膨胀倍数；高峰 `45 req/s` 要求单实例 $`\rho \le 0.80`$ 至少需几个实例？

**参考解析**：$`\rho = 0.60`$ 放大因子 `1.5`，`0.95` 升至 `19.0`，等待膨胀 `12.67` 倍；饱和服务率 `15.0 req/s`，80% 水位上限 `12.0 req/s`，至少需 `4` 个实例。

**自测 2（K8s 探针误杀推演与修复）**。容器拉权重 `50 s`、编译 `35 s`、`CUDA Graph` 捕获 `55 s`（共 `140 s`），漏配 `startupProbe` 仅配 `livenessProbe`（初等 `20 s`、周期 `10 s`、阈值 `4` 次）。求容器被杀时刻及合规参数。

**参考解析**：在第 `20 + 10 × 4 = 60` 秒被强杀陷入 `CrashLoopBackOff`；应配 `startupProbe`，容忍窗不少于 `210 s`（如 `5s × 45 = 225s`）。

**自测 3（轮询 vs 亲和路由的预填算力账）**。`8` 副本部署 `Qwen3.8-27B`（$`P = 27 \times 10^9`$ ），续轮输入 `16,000` 词（含 `12,800` 词公共前缀）。对比随机轮询（落回原卡概率 `1/8`）与亲和路由（100% 命中）的单轮期望线性预填 FLOPs。

**参考解析**：亲和路由仅算新增 `3,200` 词（`172.8 TFLOPs`）；随机轮询期望算 `14,400` 词（`777.6 TFLOPs`），多耗 `4.5` 倍算力。

**自测 4（PD 分离下两代模型 RDMA 传输对比）**。在 `100 Gbps` RoCEv2（实效 `11.25 GB/s`）上迁移 `16,000` 词，对比旧 MHA（`2 MiB/词`）与 `Qwen3.8-27B`（`64 KiB/词` 加 `151 MB` GDN 末尾态）的传输耗时。

**参考解析**：旧 MHA 载荷 `33.55 GB`，100G 网耗时 `2,982.6 ms`；`Qwen3.8-27B` 载荷 `1.20 GB`，100G 网仅需 `106.7 ms`（400G RDMA `26.7 ms`）。

**自测 5（含潮汐因子的百万词成本与盈亏边界）**。包月租 `8×H100`（单卡 `$2.50/h`，汇率 `7.20`），稳态达标词吞吐 `180,000 tok/s`，潮汐因子 `0.50`。求实摊百万词成本，以及外部 API 均价 `0.55 元/百万词` 时的盈亏临界潮汐因子。

**参考解析**：每小时支出 `144.0 元`、实产 `324` 个百万词，实摊 `0.444 元/百万词`；盈亏临界点约为 `0.404`。

### 5.3 接下来的问题在哪

本篇建立在中短窗口与常规模型规模之上。迈向超大规模场景时，整张服务账单的底层逻辑会深刻改变：一边是细粒度混合专家（MoE）大模型，从 `DeepSeek-V3 (671B)`、`Kimi K2 (1T)` 迈向 `Kimi K3 (2.8T)`[[7]](https://arxiv.org/abs/2607.24653)[[22]](https://arxiv.org/abs/2507.20534)，装权重按万亿总参买显存、前向算力却按百亿激活参计费，高并发解码下跨卡 `All-to-All` 极易成为机房瓶颈；另一边是直达 `1,000,000` 词元的超长上下文与三级存储卸载[[20]](https://arxiv.org/abs/2606.19348)[[23]](https://docs.sglang.io/docs/advanced_features/hicache)。2026 年 12 月开源的 **MFlashKV** 更进一步绕开 CPU 与文件系统，让 GPU warp 或昇腾 AIV 通过两阶段流式 API 直接读写 4 KiB 对齐的 NVMe SSD 裸块（每 GB KV 存储成本降约 99.4%）；同时 MiniMax-M4 报告在推理服务层引入 **EPD + AFD（EP16）** 分离与 **TDP 功耗墙能耗调优**（持续 prefill 下通过减少片外访存降低延迟约 6%，并采用 ABBA 交替基准消除热漂移）[[24]](https://arxiv.org/abs/2612.11484)。双参数账本、广域专家并行与百万长窗卸载怎样重塑推理经济学？下一篇 [ZTL-24｜系统｜长上下文与混合专家怎样改变账单](./24-long-context-moe.md) 展开分析。

### 5.4 诚实清单与修订记录

1. **DeepSeek-V4 缓存池结构**：官方报告给出 CSA/HCA 架构与百万上下文 KV 为 V3.2 的 `10%`，但未公布引擎层缓存池划分，第 3 章分池管理为推断；第 4 章 PD 分离定性讨论建立在前代 MLA 与 FP8 基础上。
2. **Qwen3.8-Flash 阶梯定价**：输入 1 元、输出 3 元、缓存命中 0.2 元价格核查于 2026 年 11 月，长期决策以实时报价为准。
3. **混合架构大模型通信成本**：第 5.3 节关于 MoE 跨机 All-to-All 瓶颈的论述需按具体集群拓扑与路由策略评估。

**修订记录**

| 日期 | 改了什么 |
|---|---|
| `2026-11-19` | 删除未核实规格、规范参考文献、分离代码输出块、新增诚实清单。 |
| `2026-12-12` | 在 5.3 节补充 MiniMax-M4 / MFlashKV（arXiv:2612.11484）的加速器直驱 NVMe SSD KV、AFD 与 TDP 功耗墙能耗调优指针。 |
| `2026-12-19` | 将全文与第 5 章总表数据统一对齐至第 2、4 章 Roofline 与离散事件求解器实算输出（`1.09 -> 0.39 元/百万总词`，`3P5D` 8 卡 `10.9 req/s`），清理模板化过渡块。 |

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Zhong et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. OSDI 2024, arXiv:2401.09670. [arxiv.org/abs/2401.09670](https://arxiv.org/abs/2401.09670)

[2] Yu et al. Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI 2022. [www.usenix.org/conference/osdi22/presentation/yu](https://www.usenix.org/conference/osdi22/presentation/yu)

[3] vLLM Project. vLLM V1: A Major Architecture Upgrade for LLM Inference (Automatic Prefix Caching, Chunked Prefill &amp; CUDA Graph). vLLM Blog (2025). [blog.vllm.ai/2025/01/27/v1-alpha-release.html](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)

[4] Kubernetes Authors. Configure Liveness, Readiness and Startup Probes. Kubernetes Official Documentation. [kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)

[5] Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention). NeurIPS 2024, arXiv:2312.07104. [arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)

[6] Qwen Team. Qwen3.8-27B Model Configuration and Card. Hugging Face (2026). [huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

[7] Kimi Team. Kimi K3: Open Frontier Intelligence. arXiv (2026). [arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

[8] Pan et al. Marconi: Prefix Caching for the Era of Hybrid LLMs. MLSys 2026, arXiv:2411.19379. [arxiv.org/abs/2411.19379](https://arxiv.org/abs/2411.19379)

[9] Qin et al. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. FAST 2025, arXiv:2407.00079. [arxiv.org/abs/2407.00079](https://arxiv.org/abs/2407.00079)

[10] Qwen Team. Qwen3.8-Flash Technical Report. GitHub (2026). [github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)

[11] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024). [arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[12] NVIDIA. NVIDIA H100 and RTX 5090 Architecture Specifications. NVIDIA. [resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)

[13] Patel et al. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. ISCA 2024, arXiv:2311.18677. [arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)

[14] Agrawal et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI 2024, arXiv:2403.02310. [arxiv.org/abs/2403.02310](https://arxiv.org/abs/2403.02310)

[15] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023, arXiv:2309.06180. [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[16] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388 (2025). [arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

[17] vLLM Project. vLLM Production Stack: Kubernetes Deployment, Health Probes and KV-Cache Aware Routing. GitHub. [github.com/vllm-project/production-stack](https://github.com/vllm-project/production-stack)

[18] SGLang Project. Deployment, Server Arguments and Cache-Aware Router Documentation. docs.sglang.ai. [docs.sglang.ai/](https://docs.sglang.ai/)

[19] vLLM &amp; Moonshot AI Teams. vLLM × Kimi K3: Inference at 3-Trillion-Parameter Scale (Interval State Checkpointing, Marconi Selective Caching &amp; ReplaySSM). vLLM Blog (2026). [vllm.ai/blog/2026-07-27-k3](https://vllm.ai/blog/2026-07-27-k3)

[20] DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. arXiv (2026). [arxiv.org/abs/2606.19348](https://arxiv.org/abs/2606.19348)

[21] vLLM Project. Disaggregated Prefill (KV Connector V1, NIXL &amp; Mooncake RDMA Transfer). vLLM Documentation. [docs.vllm.ai/en/latest/features/disagg_prefill.html](https://docs.vllm.ai/en/latest/features/disagg_prefill.html)

[22] Kimi Team. Kimi K2: Open Agentic Intelligence. arXiv:2507.20534 (2025). [arxiv.org/abs/2507.20534](https://arxiv.org/abs/2507.20534)

[23] SGLang Project. Hierarchical KV Caching (HiCache). SGLang Documentation. [docs.sglang.io/docs/advanced_features/hicache](https://docs.sglang.io/docs/advanced_features/hicache)

[24] MiniMax Team. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. arXiv:2612.11484 (2026). [arxiv.org/abs/2612.11484](https://arxiv.org/abs/2612.11484)

---

本章代码：[`23-serving/`](../23-serving/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/23-serving.ipynb) · 上一章：[ZTL-22｜系统｜让草稿减少解码开销](./22-speculative.md) · [目录](./README.md) · 下一章：[ZTL-24｜系统｜长上下文与混合专家怎样改变账单](./24-long-context-moe.md)
