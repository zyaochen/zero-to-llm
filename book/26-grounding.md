# ZTL-26｜工程｜让回答有可追溯的依据

> **核心命题**：把正确材料召回进窗口只是可靠问答的一半，挂上角标 `[1]` 也绝不等于推理忠实。工程上必须串通元数据隔离与首尾编排、诚实拒答契约、两阶段蕴含（NLI）门禁三级防线，根除跨版本张冠李戴、超纲强答与伪造角标三类幻觉。
>
> **使用方式与先修要求**：本篇隶属 L6 应用与 Agent 工程层，延续 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md) 的企业支付网关百万切片排障库（`8.5 万`篇手册、500 道冻结题），在单张 80 GiB H100 上部署 `Qwen3.8-27B`（下文称案例模型）。案例中 500 题 `G0 -> G3` 阶梯忠实度（`78.5% -> 96.8%`）、拒答率与集群内延迟为演示四笔账核算的建模示意前提；第 2 章的 U 型重排、UTF-8 字节区间反查与 `SHA-256` 校验，以及第 4 章的 TF-IDF + 参数槽绑定 + 否定极性两阶段核验器（7 条断言实算原始忠实度 `0.429`、精准拦截 4 条失守句）均为本地可复现的确定性算法实现。
>
> **动手实践**：第 2 章提供 U 型重排与不可变 XML 信封脚本（短角标反查精确 UTF-8 字节区间并校验 `SHA-256`）；第 4 章提供原子断言与两阶段 NLI 核验回退脚本。

**主线位置**：上一篇 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md) 打通了混合检索与交叉精排漏斗。本篇接力攻克受控生成与归因核验，做到句句有据可查、遇缺口诚实拒答；下一篇 [ZTL-27｜工程｜提示、路由与工具边界](./27-prompt-routing-tools.md) 将跨出只读边界，建立受限解码、分级路由与工具安全闸门。

## 导读 · 先给结论

- **表面挂标率达九成九仍会暗藏两成幻觉，标尺须换为上下文忠实度与拒答 F1**。在 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md) 剩余错题里，整整一半正解已进 Top-5 却在生成侧失守；纯文本裸拼会诱发跨版本张冠李戴、超纲强答与假角标洗白[[1]](https://arxiv.org/abs/2005.11401)[[2]](https://arxiv.org/abs/2305.14627)[[3]](https://arxiv.org/abs/2112.12870)。
- **加装带版本与哈希的 XML 信封并做 U 型重排，零算力代价即可砍掉七成串扰**。模型只输出短角标 `[1]`，网关后台确定性反查 UTF-8 字节偏移与 `SHA-256` 快照；排成 `[Rank1, Rank3, Rank5, Rank4, Rank2]` 并将静态指令置顶即可 `100%` 保住前缀缓存[[4]](https://arxiv.org/abs/2307.03172)[[5]](https://docs.python.org/3/library/hashlib.html)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[7]](https://arxiv.org/abs/2607.24653)。
- **用三态拒答契约配百词短思考预检，打破讨好型猜测惯性**。显式定义 `answered / partial_abstain / abstain` 三态出口并开启低档短思考先核对版本与缺口，可大幅拉升半超纲拒答率[[8]](https://arxiv.org/abs/1806.03822)[[9]](https://arxiv.org/abs/2207.05221)[[10]](https://arxiv.org/abs/2501.12948)。
- **正则查角标拦不住假推论，上线前须串接硬锚点与 `0.5B` NLI 两阶段闸门**。第一阶段 `< 2 ms` 核查角标越界与字面硬锚点，第二阶段拆出原子断言做参数槽/极性或异构 `MiniCheck` 蕴含判别，未过线子句自动回退原文摘录[[11]](https://arxiv.org/abs/2305.14251)[[12]](https://arxiv.org/abs/2404.10774)[[13]](https://arxiv.org/abs/2402.15089)。
- **依靠 3:1 混合注意力省下七成五键值显存，单张 H100 即可同卡部署全套模型**。案例模型（`64 KiB/tok`）连同精排与 NLI 总占 `72.1 GB`，可单卡同部降低硬件成本[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[14]](https://arxiv.org/abs/2505.09388)[[15]](https://arxiv.org/abs/2606.19348)。

![三级防线将支付网关生成忠实度从 78.5% 推升至 96.8%](assets/26-grounding/fig-01.svg)

**与系列其他文档的分工**：概率与字节边界见第 02、07 篇，思考预算与缓存账本见第 14、18、23、24 篇，前置检索见 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md)；下游工具路由与离线统计评测分别交由 [ZTL-27｜工程｜提示、路由与工具边界](./27-prompt-routing-tools.md) 与 [ZTL-28｜工程｜先写评测再改系统](./28-eval.md)。

## 第 1 章 · 材料进 Top-5 依然答错

在 [ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md) 剩余的 `17.6%` 错题里，整整一半并非漏召回——《`PaymentGateway v3.2` 手册》已进 Top-5 窗口，模型却仍将旧版 `v3.1` 参数嫁接给 `v3.2`、对漏网边缘超纲单强编假命令，甚至在错句尾工整挂上角标 `[1]`[[1]](https://arxiv.org/abs/2005.11401)[[2]](https://arxiv.org/abs/2305.14627)[[3]](https://arxiv.org/abs/2112.12870)[[16]](https://arxiv.org/abs/2212.08037)。

### 1.1 事实性与忠实度的区分

**事实性**（Factuality）只看回答是否合乎外部常识，**上下文忠实度**（Faithfulness）则要求每条断言仅由当前入窗切片严格蕴含[[3]](https://arxiv.org/abs/2112.12870)[[17]](https://arxiv.org/abs/2309.15217)。在私域排障中，背出不在入窗手册里的默认值也属越界违纪。本篇设定单卡 80 GiB H100 部署案例模型（BF16 权重 `54 GB`），目标门禁为：原子忠实度 `> 95.0%`、拒答 $`\mathrm{F1}_{\text{abs}} \ge 0.92`$ 、同卡总显存 `≤ 75 GB`、集群内 P95 `≤ 800 ms`、千次成本较四卡旧基线（`$0.39`）降两成以上[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

参照 ALCE 归因基准[[2]](https://arxiv.org/abs/2305.14627)[[11]](https://arxiv.org/abs/2305.14251)，将回复 $`y`$ 拆为原子断言集 $`C(y)`$ ，定义引文召回率、带留一法（Leave-One-Out）反事实判据的引文精确率与拒答 F1[[2]](https://arxiv.org/abs/2305.14627)[[8]](https://arxiv.org/abs/1806.03822)：

```math
\mathrm{Rec}_{\text{cite}}(y) = \frac{1}{|C(y)|}\sum_{c \in C(y)} \phi(D_c, c)
```

```math
\mathrm{Prec}_{\text{cite}}(y) = \frac{\sum_{c \in C(y)} \sum_{d \in D_c} \phi(D_c, c) \cdot \mathbb{I}\!\left[|D_c| = 1 \lor \phi(D_c \setminus \{d\}, c) = 0\right]}{\sum_{c \in C(y)} |D_c|}
```

```math
\mathrm{F1}_{\text{abs}} = \frac{2 P_{\text{abs}} R_{\text{abs}}}{P_{\text{abs}} + R_{\text{abs}}}, \qquad P_{\text{abs}} = \frac{\mathrm{TP}_{\text{abs}}}{\mathrm{TP}_{\text{abs}} + \mathrm{FP}_{\text{abs}}}, \quad R_{\text{abs}} = \frac{\mathrm{TP}_{\text{abs}}}{\mathrm{TP}_{\text{abs}} + \mathrm{FN}_{\text{abs}}}
```

引文精确率内置**留一法**（Leave-One-Out）反事实判据：凑数角标删去后若仍蕴含则分子归零而分母照算惩罚，真正多跳拼图的必要角标才双双计分[[2]](https://arxiv.org/abs/2305.14627)。

### 1.2 三大失守病灶的解剖

在网关库示意案例（500 题 / 1,000 条原子断言）中，裸拼基线 `G0` 表面挂标率达 `99.1%`，但原子忠实度仅 `78.5% ± 1.3%`（`215` 条失守断言、44 道错题）。更换原生长窗模型改进的是显存与算力墙，改不了纯文本裸拼的**语义作用域墙**[[7]](https://arxiv.org/abs/2607.24653)[[14]](https://arxiv.org/abs/2505.09388)[[15]](https://arxiv.org/abs/2606.19348)：

| 生成失守病灶分桶 | 失守数与占比 | 网关工单失守现场（500 题示意） | 为何原生长窗架构裸拼仍中招 |
|---|---|---|---|
| 头号病灶：跨块实体与版本串扰 | `99` 条（`46.0%`）<br>致错 20 题 | `v3.1` 旧复盘占首段、`v3.2` 正解埋第 3 段，旧超时值被嫁接给 `v3.2` | 缺硬定界符时线性层与全注意力均会混融跨段主语（第 2 章攻克） |
| 二号病灶：边缘超纲讨好强答 | `67` 条（`31.2%`）<br>致错 14 题 | 漏网库外单或半超纲题硬编虚构 `gwctl` 限流命令 | 后训练强奖详尽作答，直答模式缺预检缓冲（第 3 章攻克） |
| 三号病灶：挂真角标说假推论 | `49` 条（`22.8%`）<br>致错 10 题 | 句尾挂 `[1]` 骗过正则，却把“连接池上限 200”偷换为“重试上限 200” | 自回归先滑向高频词再就近抓编号圆谎（第 4 章攻克） |

![正解进了 Top-5 仍答错：网关 215 条失守断言拆出三大病灶](assets/26-grounding/fig-02.svg)

> **工程陷阱：拿“句末角标覆盖率 ≥ 99%”和“编号未越界”充当防幻觉上线门禁**。微调模型极易学会句末输出 `[1]` 的表面格式，存在性正则对跨版本串扰与偷换主语检出率为零[[2]](https://arxiv.org/abs/2305.14627)[[13]](https://arxiv.org/abs/2402.15089)。必须将 CI 门禁切换为原子断言级引文召回率、留一法精确率与超纲拒答 F1。

## 第 2 章 · 证据装上身份证与 U 型重排

不改一行模型权重，单靠**结构化 XML 信封**与 **U 型首尾重排**即可阻断绝大多数跨版本张冠李戴[[4]](https://arxiv.org/abs/2307.03172)[[18]](https://arxiv.org/abs/2409.02897)。

### 2.1 XML 信封与短角标反查

`<doc id="1" doc_id="pg_v32_timeout" version="v3.2" span="4120:4680" sha256="a9f37c1e90b2">...</doc>` 的闭合标签在混合架构中会触发强门控抑制，物理阻断上段残余状态滑入下段[[5]](https://docs.python.org/3/library/hashlib.html)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[18]](https://arxiv.org/abs/2409.02897)。消费元数据须严守**模型吐短标、后台做反查**：生成侧只输出短角标 `[1]`（严禁手抄文档名或 12 位哈希），网关维护当轮映射表，用 UTF-8 字节区间精准定位中英混排高亮，并在渲染时重算 12 位 `SHA-256` 捕获文档热改版。

### 2.2 U 型重排与前缀缓存保活

*Lost in the Middle* 证实长上下文存在 **U 型位置敏感规律**：首槽与紧贴提问的尾槽采信率最高，正中央证据易衰减[[4]](https://arxiv.org/abs/2307.03172)。在 3:1 混合注意力架构（案例模型 `64 KiB/tok`、`Kimi K3` `27 KiB/tok`[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[7]](https://arxiv.org/abs/2607.24653)）上，线性层递推遗忘因子衰减中腹细节，全局注意力头汇聚首尾：

```math
S_t = (I - \beta_t k_t k_t^\top)\mathrm{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top
```

线性层递推时，遗忘因子会随步长缓慢衰减中腹细节。负责跨段寻址的 16 层 GQA 或 24 层 MLA 全局头，则强烈汇聚于开头锚点（Pos 1）与紧贴提问的尾槽（Pos 5）。拿到精排降序候选 $`r_1 \dots r_5`$ 后，应采用奇数位居左、偶数位倒序居右的 **U 型重排**[[4]](https://arxiv.org/abs/2307.03172)：

```math
\pi_{\text{U}}(r_1, r_2, r_3, r_4, r_5) = [r_1,\; r_3,\; r_5,\; r_4,\; r_2]
```

将静态系统指令（`680` 词）固定置顶、动态 XML 证据块按 U 型重排后置，既把 `Rank1 / Rank2` 置于首尾高注意力区、将旧版 `v3.1` 压入后腰，又能 `100%` 复用前缀缓存[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。核验代码如下：

*U 型首尾重排 + 不可变 XML 证据信封组装 + 短角标确定性字节区间与哈希反查*

```python
import hashlib

RANKED_CHUNKS = [
    {"doc_id": "pg_v32_timeout", "ver": "v3.2", "b_start": 4120,
     "text": "ERR-5042 清算读超时：建议 max_retry=3, backoff=200ms，严禁关闭幂等锁。"},
    {"doc_id": "pg_v32_idemp",   "ver": "v3.2", "b_start": 8300,
     "text": "重试请求须携带唯一 Idempotency-Key，服务端锁窗口为 24h。"},
    {"doc_id": "pg_v32_pool",    "ver": "v3.2", "b_start": 6200,
     "text": "高并发清算期建议连接池上限 max_pool_size=200，空闲 60s 回收。"},
    {"doc_id": "pg_v31_legacy",  "ver": "v3.1", "b_start": 1050,
     "text": "旧版 v3.1 曾设 read_timeout=5000ms，该配置已在 v3.2 废止。"},
    {"doc_id": "pg_v32_metrics", "ver": "v3.2", "b_start": 9410,
     "text": "超时告警指标为 gw_upstream_timeout_total，阈值 P99 < 300ms。"},
]

def build_u_envelope(ranked: list[dict]) -> tuple[str, dict[int, dict]]:
    u_ordered = ranked[0::2] + ranked[1::2][::-1]  # [Rank1, Rank3, Rank5, Rank4, Rank2]
    xml_blocks, registry = [], {}
    for idx, ch in enumerate(u_ordered, start=1):
        raw = ch["text"].encode("utf-8")
        sha12 = hashlib.sha256(raw).hexdigest()[:12]
        span = f"{ch['b_start']}:{ch['b_start'] + len(raw)}"
        registry[idx] = {**ch, "byte_span": (ch["b_start"], ch["b_start"] + len(raw)), "sha12": sha12}
        xml_blocks.append(
            f'<doc id="{idx}" doc_id="{ch["doc_id"]}" version="{ch["ver"]}" '
            f'span="{span}" sha256="{sha12}">\n{ch["text"]}\n</doc>'
        )
    return "\n".join(xml_blocks), registry

def resolve_citation(cite_id: int, snippet: str, registry: dict[int, dict]) -> dict:
    meta = registry[cite_id]
    raw_doc = meta["text"].encode("utf-8")
    assert hashlib.sha256(raw_doc).hexdigest()[:12] == meta["sha12"], "源文档快照已漂移!"
    sub = snippet.encode("utf-8")
    b0 = meta["byte_span"][0] + max(raw_doc.find(sub), 0)
    return {"doc_id": meta["doc_id"], "ver": meta["ver"], "exact_bytes": (b0, b0 + len(sub)), "sha12": meta["sha12"]}

xml_ctx, reg = build_u_envelope(RANKED_CHUNKS)
print("U型槽位顺序:", [f"[{i}]{reg[i]['doc_id']}({reg[i]['ver']})" for i in reg])
print("反查角标[5]:", resolve_citation(5, "Idempotency-Key", reg))
print("信封总长:", len(xml_ctx), "字符 | 注册角标数:", len(reg))
```

*输出*

```text
U型槽位顺序: ['[1]pg_v32_timeout(v3.2)', '[2]pg_v32_pool(v3.2)', '[3]pg_v32_metrics(v3.2)', '[4]pg_v31_legacy(v3.1)', '[5]pg_v32_idemp(v3.2)']
反查角标[5]: {'doc_id': 'pg_v32_idemp', 'ver': 'v3.2', 'exact_bytes': (8328, 8343), 'sha12': 'ff2aa74e2d39'}
信封总长: 715 字符 | 注册角标数: 5
```

上述脚本实测：U 型重排把原排第 2 的幂等规范移至尾槽 `[5]` 紧贴提问、将 `v3.1` 废弃复盘压入后腰槽 `[4]`；`resolve_citation` 反查 `[5]` 精准定位 UTF-8 字节区间 `(8328, 8343)` 并断言 12 位 `SHA-256` 指纹 `ff2aa74e2d39`，信封总长 `715` 字符。

![XML 证据信封焊死版本主键，U 型首尾重排砍掉七成张冠李戴](assets/26-grounding/fig-03.svg)

| 上下文容器与排位方案 | 提示词结构与顺序 | 前缀缓存命中与预填充耗时 | 张冠李戴数与全集忠实度 |
|---|---|---|---|
| G0：纯文本顺排拼接 | 固定指令 + `\n\n` 裸拼 `[R1..R5]` | 命中 680 词；预填 `101 ms` | 串扰 `99` 条；忠实度 `78.5%` |
| 仅加 XML 信封（顺排） | 固定指令 + `<doc version=...>` 顺排 | 命中 680 词；预填 `103 ms` | 串扰降至 `51` 条；忠实度 `83.1%` |
| 动态证据置顶 + U 型排位 | 先放动态 `<doc>`，末尾放固定指令 | 缓存命中 `0%`；预填退化至 `125 ms` | 串扰 `30` 条；忠实度 `86.1%`（丢缓存） |
| G1：静态置顶 + XML + U 型 | 固定指令置顶 + XML `[R1,R3,R5,R4,R2]` | 缓存 `100%` 命中；预填 `101 ms` | 串扰仅 `28` 条；忠实度 `86.4%` |

> **工程陷阱：要求大模型在输出 JSON 里自数源文档字节偏移并手抄 12 位哈希串**。BPE 模型无法逐字节累加且手抄哈希易漂移，会导致高亮框切在半个汉字上或误报篡改。字节区间与 `SHA-256` 必须由分块代码预置进网关字典，模型只输出短角标 `[1]`。

## 第 3 章 · 拒答契约与短思考预检

即使精排阈值拦截了 `86.7%` 明显库外题，仍有漏网边缘单和“前半问有据、后半问无据”的**半超纲组合单**[[8]](https://arxiv.org/abs/1806.03822)[[9]](https://arxiv.org/abs/2207.05221)。

### 3.1 两级拒答契约设计

后训练对齐语料强奖详尽作答，令模型在证据不足时自带**讨好型猜测偏置**[[9]](https://arxiv.org/abs/2207.05221)：

```math
\log P_\theta(y_{\text{guess}} \mid q, \hat{D}_{\text{partial}}) \gg \log P_\theta(y_{\text{refuse}} \mid q, \hat{D}_{\text{partial}})
```

二元出口会把半超纲题逼入两难，治本方案是设立**三态结构化拒答契约**[[8]](https://arxiv.org/abs/1806.03822)[[19]](https://arxiv.org/abs/2310.11511)：

- **全据直答（`status = "answered"`）**：版本与全部子问均有 `<doc>` 支撑，逐句挂 `[id]` 作答。
- **局部拒答（`status = "partial_abstain"`）**：专治半超纲单，仅答有据半问并必填 `missing_aspect` 声明缺失维度，严禁猜测。
- **全量拒答（`status = "abstain"`）**：入窗切片版本全错或实体无关时正文置空并引导人工核查。

### 3.2 短思考预检的时延账

若关闭思考直出 JSON，首字段 `"status"` 迫使模型在吐第 4 个词元就仓促拍板，导致半超纲拒答率撞上天花板。将案例模型锁定在**低档思考**（`reasoning_effort="low"`），限定 `80～120` 词元在 `<think>` 内完成三步归因预检（核版本 -> 映射子问 -> 定 `status`），并在多轮新检索时设 `preserve_thinking=False` 防旧思考残迹污染[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.12948)。百词草稿在案例模型上仅增约 `6.25 MiB` KV，配合 MTP 块扩散（均接 `4.80` 词、步耗约 `8.5 ms`）约增 `180 ms`：

| 拒答与思考归因机制 | 核心控制逻辑（单卡案例模型） | 思考词元与集群内 P95 时延 | 半超纲拒答率与全集忠实度 |
|---|---|---|---|
| 纯自然语言提示拒答 | 仅写“无依据请答不知道”，非思考直出 | 思考 `0` 词；总 P95 `428 ms` | 半超纲 `41.0%`；忠实度 `86.4%` |
| 三态契约 + 非思考直答 | 输出三态 JSON，`thinking=False` 首词定态 | 思考 `0` 词；总 P95 `435 ms` | 半超纲 `64.0%`（首词早产误判） |
| G2：三态契约 + 低档短思 | `effort="low"` 先核版本与缺口再填 `status` | 思考约 `100` 词；`615 ms`（`+180 ms`） | 半超纲 `93.5%`；忠实度 `92.6%` |
| 无约束长链思考（`xhigh`） | 放开千词自由推演 | 思考约 `1,150` 词；`1,780 ms`（超标） | 半超纲 `94.1%`（边际仅 `+0.6pt`） |

![三态拒答契约配 100 词短思考预检，半超纲拒答准确率跃升至 93.5%](assets/26-grounding/fig-04.svg)

> **工程陷阱：关闭思考模式抢延迟，却把分类结论字段 `"status"` 排在 JSON 最开头**。因果解码器无法预知后文，首字段 `"status"` 会逼迫模型在核对证据前盲填 `"answered"`[[18]](https://arxiv.org/abs/2409.02897)。首选开启 `reasoning_effort="low"`；若必须关思考，应先输出证据核对表、最后输出 `status`。

## 第 4 章 · 两阶段 NLI 核验闸门

经过 `G1` 与 `G2` 后，最隐蔽的隐患仍是**角标洗白（Citation Laundering）**：模型把“连接池上限 200”偷换为“重试上限 200 `[2]`”，编号合法、数字出自原文，单靠正则完全漏检[[2]](https://arxiv.org/abs/2305.14627)[[12]](https://arxiv.org/abs/2404.10774)。

### 4.1 两阶段核验设计

同源大模型自审因共享预训练共现先验，漏检率常超 `35%`[[13]](https://arxiv.org/abs/2402.15089)。兼顾低延迟与辨识力的解法是**CPU 硬锚点校验 + 异构轻量 NLI 蕴含判别**两阶段漏斗[[11]](https://arxiv.org/abs/2305.14251)[[12]](https://arxiv.org/abs/2404.10774)[[17]](https://arxiv.org/abs/2309.15217)：

- **第一阶段：确定性硬锚点校验（CPU，`< 2 ms`）**：核查角标非空未越界、`sha256` 未漂移，并比对断言中的错误码、配置键与数值字面量是否全出自所引原文。
- **第二阶段：原子断言轻量 NLI 判别（GPU 单批约 `38 ms`）**：调用异构小模型（如 `0.5B MiniCheck`[[12]](https://arxiv.org/abs/2404.10774)）逐条计算 $`P_{\text{entail}}(d_j \Rightarrow c)`$ ，标定门限 $`\gamma = 0.75`$ ，执行留一法裁剪凑数角标；未过线断言直接确定性降级，原地替换为原文逐字摘录：

```math
S_{\text{faith}}(y) = \frac{1}{|C(y)|}\sum_{c \in C(y)} \mathbb{I}\!\left[\max_{j \in \text{cite}(c)} P_{\text{entail}}(d_j \Rightarrow c) \ge \gamma\right]
```

遇到多跳断言且单篇分低于 $`\gamma`$ 时，核验器会自动补测一次拼接前提的蕴含分。网关同时执行**留一法裁剪**，剔除删去后不影响达标的凑数角标。一旦某句未过门限，网关直接触发**确定性降级**，将该失守句原地替换为所引 `<doc>` 的逐字原句摘录。

### 4.2 实战代码与成本对账

下方代码串联了硬锚点核对、NLI 蕴含分核算、冗余角标裁剪与原文回退。它在“连接池 200 偷换为重试上限 200”案例上复现了精准拦截：

*两阶段引文与原子断言忠实度核验器：确定性锚点校验 + NLI 蕴含门禁与原文回退*

```python
import math
import re
from collections import Counter

DOCS = {
    1: {"ver": "v3.2", "text": "ERR-5042 清算读超时：建议 max_retry=3, backoff=200ms，严禁关闭幂等锁。"},
    2: {"ver": "v3.2", "text": "高并发清算期建议连接池上限 max_pool_size=200，空闲 60s 回收。"},
    5: {"ver": "v3.2", "text": "重试请求须携带唯一 Idempotency-Key，服务端锁窗口为 24h。"},
}

# 跨中英技术参数槽同义归一词表（仅做槽位标识归一，不含硬编码断言规则）
SLOT_MAP = {
    "max_retry": "S_RETRY", "retry": "S_RETRY", "重试": "S_RETRY",
    "max_pool_size": "S_POOL", "pool": "S_POOL", "连接池": "S_POOL",
    "backoff": "S_BACKOFF", "退避": "S_BACKOFF",
    "idle": "S_IDLE", "空闲": "S_IDLE",
    "锁窗口": "S_LOCK_WIN", "窗口": "S_LOCK_WIN",
    "idempotency-key": "S_IDEMP_KEY",
}
NEG_PAT = re.compile(r"(?:严禁|禁止|不得|不可|切勿|不要)([^，。；,.;]{2,10})")
VAL_PAT = re.compile(r"(?<![A-Za-z0-9_-])(\d+(?:ms|s|h)?)")

def extract_anchors(text: str) -> set[str]:
    return set(re.findall(r"ERR-\d+|\d+(?:ms|s|h)?", text))

def tokenize(text: str) -> list[str]:
    low = text.lower()
    toks = re.findall(r"err-\d+|[a-z][a-z0-9_-]+|\d+(?:ms|s|h)?", low)
    for seg in re.findall(r"[一-鿿]+", text):
        toks.extend(seg[i:i + 2] for i in range(len(seg) - 1)) if len(seg) >= 2 else toks.append(seg)
    normed = [SLOT_MAP.get(t, t) for t in toks]
    for k, v in SLOT_MAP.items():
        if k in low:
            normed.append(v)
    return normed

def build_idf(docs: dict[int, dict]) -> dict[str, float]:
    df: Counter[str] = Counter()
    for d in docs.values():
        for t in set(tokenize(d["text"])):
            df[t] += 1
    n = len(docs)
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

def extract_slot_bindings(text: str) -> list[tuple[str, str]]:
    """为文本中每个数值提取紧邻前文（18 字符窗口内最近）的支配参数槽，形成 (slot, value) 绑定"""
    low = text.lower()
    bindings = []
    for m in VAL_PAT.finditer(text):
        val = m.group(1)
        if m.start() > 0 and text[m.start() - 1] == "-":
            continue  # 跳过 ERR-5042 等错误码内部数字
        win = low[max(0, m.start() - 18):m.start()]
        best_slot, best_pos = "S_GENERIC", -1
        for kw, slot in SLOT_MAP.items():
            pos = win.rfind(kw)
            if pos > best_pos:
                best_pos, best_slot = pos, slot
        bindings.append((best_slot, val))
    return bindings

def entailment_score(premise: str, claim: str, idf: dict[str, float]) -> float:
    """TF-IDF 加权词项覆盖 + 数值参数槽绑定校验 + 否定作用域极性守卫（生产环境可替换为 MiniCheck-0.5B）"""
    p_toks, c_toks = set(tokenize(premise)), set(tokenize(claim))
    w_tot = sum(idf.get(t, 1.4) for t in c_toks) or 1.0
    lex_cov = sum(idf.get(t, 1.4) for t in c_toks if t in p_toks) / w_tot

    # 实体-数值参数槽绑定核验（自动捕获“连接池 200 -> 重试上限 200”等主语偷换）
    p_binds, c_binds = extract_slot_bindings(premise), extract_slot_bindings(claim)
    slot_factor, conflict = 1.0, False
    if c_binds:
        matched = 0
        for cs, cv in c_binds:
            same_val_slots = {ps for ps, pv in p_binds if pv == cv}
            if cs in same_val_slots or (cs == "S_GENERIC" and same_val_slots):
                matched += 1
            elif same_val_slots:
                conflict = True
        slot_factor = 0.0 if conflict else (matched / len(c_binds))

    # 否定作用域极性检测：若原文禁止某行为而断言提及该行为却丢失否定词，判定极性冲突
    for neg_span in NEG_PAT.findall(premise):
        span_toks = set(tokenize(neg_span))
        if span_toks and len(span_toks & c_toks) / len(span_toks) >= 0.5 and not NEG_PAT.search(claim):
            conflict = True

    raw = (0.12 * lex_cov) if conflict else (0.55 * lex_cov + 0.45 * slot_factor)
    return round(1.0 / (1.0 + math.exp(-7.5 * (raw - 0.52))), 3)

def two_stage_verify(claims: list[dict], docs: dict[int, dict], gamma: float = 0.75) -> dict:
    idf = build_idf(docs)
    passed, safe_lines = 0, []
    for item in claims:
        c, cids = item["claim"], item["cites"]
        valid_ids = [j for j in cids if j in docs]
        joined = " ".join(docs[j]["text"] for j in valid_ids)
        anchors_ok = bool(valid_ids) and (extract_anchors(c) <= extract_anchors(joined))
        scores = {j: entailment_score(docs[j]["text"], c, idf) for j in valid_ids} if anchors_ok else {}
        p_max = max(scores.values(), default=0.0)
        if anchors_ok and p_max >= gamma:
            passed += 1
            pruned = [j for j, s in scores.items() if s >= gamma]
            safe_lines.append(f"[PASS p={p_max:.2f}] {c} {pruned}")
        else:
            reason = "锚点/越界拦截" if not anchors_ok else f"槽位/极性拦截 p={p_max:.2f}"
            raw_quote = docs[valid_ids[0]]["text"] if valid_ids else "引用编号越界，已拦截"
            safe_lines.append(f"[FALLBACK {reason}] {raw_quote}")
    return {"S_faith": round(passed / len(claims), 3), "safe_output": safe_lines}

ans_claims = [
    {"claim": "遇到 ERR-5042 建议设 max_retry=3 且退避 200ms", "cites": [1, 2]},
    {"claim": "高并发期可将重试上限调至 200", "cites": [2]},
    {"claim": "重试须携带 Idempotency-Key 且锁窗口 24h", "cites": [5]},
    {"claim": "ERR-5042 清算读超时排查期间可关闭幂等锁", "cites": [1]},
    {"claim": "高并发期连接池空闲 30s 回收", "cites": [2]},
    {"claim": "高并发清算期连接池上限为 200 且空闲 60s 回收", "cites": [2]},
    {"claim": "清算超时可跳过幂等校验", "cites": [99]},
]
res = two_stage_verify(ans_claims, DOCS, gamma=0.75)
print("核验前原始忠实度:", res["S_faith"], f"({sum(ln.startswith('[PASS') for ln in res['safe_output'])}/{len(ans_claims)})")
for ln in res["safe_output"]:
    print(" ->", ln)
```

*输出*

```text
核验前原始忠实度: 0.429 (3/7)
 -> [PASS p=0.91] 遇到 ERR-5042 建议设 max_retry=3 且退避 200ms [1]
 -> [FALLBACK 槽位/极性拦截 p=0.03] 高并发清算期建议连接池上限 max_pool_size=200，空闲 60s 回收。
 -> [PASS p=0.94] 重试须携带 Idempotency-Key 且锁窗口 24h [5]
 -> [FALLBACK 槽位/极性拦截 p=0.04] ERR-5042 清算读超时：建议 max_retry=3, backoff=200ms，严禁关闭幂等锁。
 -> [FALLBACK 锚点/越界拦截] 高并发清算期建议连接池上限 max_pool_size=200，空闲 60s 回收。
 -> [PASS p=0.95] 高并发清算期连接池上限为 200 且空闲 60s 回收 [2]
 -> [FALLBACK 锚点/越界拦截] 引用编号越界，已拦截
```

上方确定性两阶段核验脚本在 7 条正反例上实算得出核验前原始忠实度 `0.429 (3/7)`：3 条合法断言以 `p = 0.91 / 0.94 / 0.95` 通过且自动裁剪首句陪跑编号 `[2]`；主语偷换（“重试上限 200”）与漏读否定词（“可关闭幂等锁”）被参数槽绑定与极性守卫打出 `p = 0.03 / 0.04` 拦截回退原文；幻觉数字 `30s` 与越界编号 `[99]` 在第一阶段即被硬锚点拦截。

![两阶段原子断言与轻量 NLI 闸门，40 ms 戳穿“真角标配假推论”](assets/26-grounding/fig-05.svg)

| 上线前归因核验方案 | 角标洗白检出率（49 条示意） | 新增显存与集群内 P95 延迟 | 工程适用边界 |
|---|---|---|---|
| 仅正则校验角标编号 | `0.0%`（仅拦越界假编号） | `0 GB`；`< 1 ms` | 对偷换主语与漏读否定词无防御力 |
| 同源大模型自审 | `63.3%`（漏检逾三成） | 复用底座；`+490 ms` | 同源共现盲区易放水[[13]](https://arxiv.org/abs/2402.15089) |
| 异构旗舰盲审（API） | `93.9%` | 跨网调用；`+780 ms` 费翻倍 | 适合离线黄金集抽检，不宜卡在线上 |
| G3：硬锚点 + `0.5B` NLI | `91.8%`（未过线回退原句） | `1.00 GB`；合计 `+40 ms` | 线上实时首选，异构解耦且单卡共生 |

> **工程陷阱：跳过原子断言拆解，把整段三百字回复直接塞给 NLI 模型算单一总分**。大面积真句会主导注意力掩盖末尾半句幻觉，且超 512 词元会静默截断[[11]](https://arxiv.org/abs/2305.14251)[[12]](https://arxiv.org/abs/2404.10774)。必须拆至单主谓宾原子断言逐条过筛，哪句失守精准回退哪句。

## 第 5 章 · 可追溯生成四笔账总收口、核对清单与自测

本章归档支付网关问答从 `G0` 到 `G3` 的四笔账（单张 80 GiB H100 同卡部署案例底座、`0.56B Reranker` 与 `0.5B MiniCheck`，跨公网抖动未计入）、8 项上线核对清单与 5 道自测题[[2]](https://arxiv.org/abs/2305.14627)[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

### 5.1 G0 到 G3 四笔账定案总表与上线核对清单

![网关问答 G0 到 G3 总收口：单卡 H100 忠实度达 96.8% 且端到端达标 93.6%](assets/26-grounding/fig-06.svg)

| 四笔账核验维度 | G0 裸拼直答基线 | G1 XML 信封 + U 型排位 | G2 三态契约 + 短思预检 | G3 两阶 NLI 投产定案 |
|---|---|---|---|---|
| 效果账（500 题示意） | 忠实度 `78.5% ± 1.3%`<br>半超纲拒答 `41.0%`<br>端到端 `82.4%` | 忠实度 `86.4% ± 1.1%`<br>串扰砍掉 `71.7%`<br>端到端 `87.2%` | 忠实度 `92.6% ± 0.8%`<br>半超纲拒答 `93.5%`<br>端到端 `91.4%` | 忠实度 `96.8% ± 0.6%`<br>引文精确率 `95.2%`<br>端到端 `93.6% ± 1.1%` |
| 显存账（单卡 H100） | 27B 权重 `54.0 GB`<br>混合 KV 池 `16.0 GB`<br>精排 `1.12 GB` | 总占 `71.12 GB`<br>静态前缀 680 词复用 | 总占 `71.12 GB`<br>百词思考增 `6.4 MiB`/单 | 加 NLI `1.00 GB` 共 `72.12 GB`<br>（较四卡 32B 省 `75%` GPU） |
| 时延账（集群内 P95） | `47 + 101 + 280 = 428 ms` | `435 ms`（零额外代价） | 增短思 `+180 ms` = `615 ms` | 增硬筛 `2 ms` + NLI `38 ms` = `655 ms` |
| 成本与监控留证 | `$0.25 / 千次` | `$0.25 / 千次`（落盘 `sha256`） | `$0.27 / 千次`（拒答日志反哺手册） | `$0.28 / 千次`（较旧四卡降 `28.2%`）；监控 `nli_fallback_rate` |

> **上线核对清单：可追溯 RAG 生成与防幻觉系统上线前必查 8 项**
>
> - **验收标尺切换至上下文忠实度**：废除表面挂标率，考核原子断言级 ALCE 引文召回率、留一法精确率与拒答 F1[[2]](https://arxiv.org/abs/2305.14627)。
> - **XML 证据信封绑定版本与快照指纹**：闭合 `<doc id doc_id version span sha256>` 隔离跨版本文档[[18]](https://arxiv.org/abs/2409.02897)。
> - **生成吐短编号与后台反查解耦**：只输出 `[1]`，网关反查 UTF-8 字节区间并校验 `SHA-256`[[5]](https://docs.python.org/3/library/hashlib.html)。
> - **U 型首尾重排与前缀缓存兼顾**：`[R1, R3, R5, R4, R2]` 分置首尾且固定指令置顶[[4]](https://arxiv.org/abs/2307.03172)。
> - **局部与全量两级结构化拒答出口**：同时具备 `partial_abstain`（必填 `missing_aspect`）与 `abstain`[[8]](https://arxiv.org/abs/1806.03822)。
> - **低档短思考归因预检先于状态落子**：先核版本与缺口再填 `status`[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2501.12948)。
> - **异构轻量 NLI 两阶段原子核验**：2 ms 硬锚点 + 异构判别器（如 `0.5B MiniCheck`），禁用同源模型自审[[12]](https://arxiv.org/abs/2404.10774)[[13]](https://arxiv.org/abs/2402.15089)。
> - **未过线断言原文回退与改版黄牌闭环**：低于门限自动回退原文摘录，渲染时重算 `SHA-256` 捕获改版。

### 5.2 自测题与参考解析

**自测题 1（ALCE 引文召回率、留一法精确率与 F1 手算）**。某回复含 4 条原子断言：$`c_1`$ 挂 `[1]`、`[3]`（删 `[3]` 仍蕴含、删 `[1]` 破裂），$`c_2`$ 挂 `[2]`、`[5]`（须联立才蕴含），$`c_3`$ 挂 `[1]` 蕴含，$`c_4`$ 挂 `[2]` 偷换主语不蕴含。求引文召回率、精确率与引文 F1[[2]](https://arxiv.org/abs/2305.14627)。

**参考解析**：召回率 `3/4 = 75.0%`，必要角标共 `4/6 ≈ 66.7%`，引文 F1 约 `70.6%`。

**自测题 2（U 型排位、前缀缓存与字节坐标反查）**。精排降序 `A, B, C, D, E` 写出抗迷失排位并解释固定指令置顶原因；切片 `B` 字节区间 `8300:8420`，摘录起始偏移 `28`、长 `15` 字节，求高亮区间[[4]](https://arxiv.org/abs/2307.03172)。

**参考解析**：排位 `[A, C, E, D, B]`；前缀缓存从左向右精确匹配，动态 `<doc>` 置顶会导致固定指令缓存 `100%` 失效；精确区间 `[8328, 8343)`。

**自测题 3（混合 KV 显存账与短思考 MTP 时延手算）**。并发 `32` 条 `4,096` 词工单，对比全注意力基线（`256 KiB/tok`）与案例模型（`64 KiB/tok`）KV 显存；MTP 单步 `8.0 ms`、均接 `4.80` 词，生成 `108` 思考词耗多少毫秒[[6]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)？

**参考解析**：全注意力 `32.0 GiB` vs 案例模型 `8.0 GiB`（净省 `24.0 GiB`）；`108 / 4.80 × 8.0 = 180.0 ms`。

**自测题 4（两阶段原子断言忠实度手算与降级）**。门限 `0.75`，3 条断言：$`c_1`$ 挂 `1, 4` 得 `0.91, 0.22`，$`c_2`$ 挂 `5` 得 `0.83`，$`c_3`$ 挂 `2, 3` 单篇 `0.19, 0.64` 并集 `0.68`。求原始忠实度与处置[[12]](https://arxiv.org/abs/2404.10774)。

**参考解析**：原始忠实度 `2/3 ≈ 66.7%`；保留精简角标后的前两句，$`c_3`$ 自动回退切片 `3` 原文摘录。

**自测题 5（超纲拒答混淆矩阵与拒答 F1 手算）**。500 题含 400 完备题与 100 缺口题；触发拒答 98 次（92 次命中缺口题、6 次误伤完备题）。求拒答召回率、精确率、误拒率与拒答 F1[[8]](https://arxiv.org/abs/1806.03822)。

**参考解析**：召回率 `92.0%`、精确率 `93.88%`、误拒率 `1.5%`、拒答 F1 约 `92.9%`。

### 5.3 诚实清单与修订记录

**未核实与有时效的说法**：

1. 500 题 `G0 -> G3` 阶梯忠实度、短思考 `180 ms` 增量与集群内 P95 均为建模示意场景参数，不同硬件与真实业务分布需独立实测标定。
2. 单张 H100 显存余量依赖并发与 Batch 大小，高负载下余量收缩。

**修订记录**

| 日期 | 改了什么 |
|---|---|
| `2026-11-19` | 按系列规范重构标题、新增诚实清单与事实账、分离代码输出块。 |
| `2026-12-19` | 明确 500 题示意前提与第 2/4 章确定性算法实算边界，清理模板化过渡块。 |

### 5.4 接下来的问题在哪

走完检索与可追溯生成后，值班研发随即提出进一步诉求：能否直接实时查询线上 Prometheus 过去 5 分钟 `ERR-5042` 错误率，并在确认超标后下发网关限流开关？一旦大模型跨出只读安全屋读写生产接口，格式崩溃与间接提示注入便会直接威胁线上安全。下一篇 [ZTL-27｜工程｜提示、路由与工具边界](./27-prompt-routing-tools.md) 将建立受限解码、分级路由与 MCP 工具安全闸门。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Lewis, P., Perez, E., Piktus, A. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020, arXiv:2005.11401 [arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)

[2] Gao, T., Yen, H., Yu, J. and Chen, D. Enabling Large Language Models to Generate Text with Citations (ALCE). EMNLP 2023, arXiv:2305.14627 [arxiv.org/abs/2305.14627](https://arxiv.org/abs/2305.14627)

[3] Rashkin, H., Bohnet, B., Tomar, M. et al. Measuring Attribution in Natural Language Generation Models (AIS). Computational Linguistics 2023, arXiv:2112.12870 [arxiv.org/abs/2112.12870](https://arxiv.org/abs/2112.12870)

[4] Liu, N. F., Lin, K., Hewitt, J. et al. Lost in the Middle: How Language Models Use Long Contexts. TACL 2024, arXiv:2307.03172 [arxiv.org/abs/2307.03172](https://arxiv.org/abs/2307.03172)

[5] Python Software Foundation. hashlib: Secure hashes and message digests (SHA-256). Python 3 Documentation [docs.python.org/3/library/hashlib.html](https://docs.python.org/3/library/hashlib.html)

[6] Qwen Team. Qwen3.8-27B Model Card and Configuration. Hugging Face (2026). [huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

[7] Kimi Team. Open Frontier Intelligence. arXiv:2607.24653 (2026). [arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

[8] Rajpurkar, P., Jia, R. and Liang, P. Know What You Don't Know: Unanswerable Questions for SQuAD (SQuAD 2.0). ACL 2018, arXiv:1806.03822 [arxiv.org/abs/1806.03822](https://arxiv.org/abs/1806.03822)

[9] Kadavath, S., Conerly, T., Askell, A. et al. Language Models (Mostly) Know What They Know. arXiv:2207.05221 (2022) [arxiv.org/abs/2207.05221](https://arxiv.org/abs/2207.05221)

[10] DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948 (2025) [arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)

[11] Min, S., Krishna, K., Lyu, X. et al. FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation. EMNLP 2023, arXiv:2305.14251 [arxiv.org/abs/2305.14251](https://arxiv.org/abs/2305.14251)

[12] Tang, L., Laban, P. and Durrett, G. MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents. EMNLP 2024, arXiv:2404.10774 [arxiv.org/abs/2404.10774](https://arxiv.org/abs/2404.10774)

[13] Li, X., Yue, X., Liao, Z. and Sun, H. AttributionBench: How Hard is Automatic Attribution Evaluation? ACL (2024). [arxiv.org/abs/2402.15089](https://arxiv.org/abs/2402.15089)

[14] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388 (2025) [arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

[15] DeepSeek-AI. Towards Highly Efficient Million-Token Context Intelligence. arXiv:2606.19348 (2026). [arxiv.org/abs/2606.19348](https://arxiv.org/abs/2606.19348)

[16] Bohnet, B., Tran, V. Q., Verga, P. et al. Attributed Question Answering: Evaluation and Modeling for Attributed Large Language Models. TACL 2023, arXiv:2212.08037 [arxiv.org/abs/2212.08037](https://arxiv.org/abs/2212.08037)

[17] Es, S., James, J., Espinosa-Anke, L. and Schockaert, S. RAGAS: Automated Evaluation of Retrieval Augmented Generation. EACL 2024, arXiv:2309.15217 [arxiv.org/abs/2309.15217](https://arxiv.org/abs/2309.15217)

[18] Zhang, J., Bai, Y., Lv, X. et al. LongCite: Enabling LLMs to Generate Fine-grained Citations in Long-context QA. arXiv:2409.02897 (2024) [arxiv.org/abs/2409.02897](https://arxiv.org/abs/2409.02897)

[19] Asai, A., Wu, Z., Wang, Y., Sil, A. and Hajishirzi, H. Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. ICLR 2024, arXiv:2310.11511 [arxiv.org/abs/2310.11511](https://arxiv.org/abs/2310.11511)

---

本章代码：[`26-grounding/`](../26-grounding/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/26-grounding.ipynb) · 上一章：[ZTL-25｜工程｜先把相关材料找出来](./25-retrieval.md) · [目录](./README.md) · 下一章：[ZTL-27｜工程｜提示、路由与工具边界](./27-prompt-routing-tools.md)
