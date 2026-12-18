# ZTL-25｜工程｜先把相关材料找出来

> **核心命题**：RAG 问答的准确率上限在进入大模型之前就已被检索窗口决定，优化必须从检索端开始。先用锁定标准集分母的离线标尺定位漏检根因，再依次走通路径保语境切块、词面与向量双路互补，以及秩融合配交叉精排瘦身三级漏斗，最终在 Top-5 窄预算内逼近九成召回并省去六成推理成本。
>
> **使用方式与先修要求**：本篇开启 L6 应用与 Agent 工程层。阅读前建议先熟悉向量内积与余弦度量（第 01 篇）、子词分词契约（[ZTL-07｜模型｜亲手实现分词](./07-tokenizer.md)）与长上下文预填充账单（[ZTL-24｜系统｜长上下文与混合专家怎样改变账单](./24-long-context-moe.md)）。全篇以企业支付与结算微服务排障知识库（`8.5 万`篇手册、$`N = 10^6`$ 切片、500 道冻结评测题）为贯穿案例，从初代基线 `V0`（`Recall@5 = 54.0%`）逐章推进至 `V3`（`89.0%`）；案例各阶段的召回率、时延与千次单价为演示四笔账核算的建模示意场景，离线标尺公式、HNSW SQ8 内存核算以及 `BM25 + Dense + RRF` 排序均可由配套脚本本地实算复现。
>
> **动手实践**：第 1 章提供锁定相关集分母 $`|R_q|`$ 并独立核算无答案空集拦截率的离线评测器脚本；第 3 章提供 40 行自包含 `BM25`、归一化向量与 $`\mathrm{RRF}(\kappa = 60)`$ 混合检索脚本。

**主线位置**：上一篇 [ZTL-24｜系统｜长上下文与混合专家怎样改变账单](./24-long-context-moe.md) 算清了混合专家与百万上下文的显存及缓存成本账。单次线上请求不可能每次遍历亿级私有语料，本篇专攻生成前的检索漏斗；高纯度证据送入窗口后，下一篇 [ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md) 将接力管住引用溯源、诚实拒答与忠实度核验。

## 导读 · 先给结论

- **先立标尺再改系统，离线评测须锁定全库相关集 $`|R_q|`$ 作分母并剥离无答案题**。候选窗外无事实，靠长窗口硬塞百段只会诱发中间迷失与延迟失控；单证据题在 $`k = 5`$ 下 `Precision@5` 满分仅 `20%`，不宜作主指标；库外无答案题须独立核算空集拦截率[[1]](https://arxiv.org/abs/2005.11401)[[2]](https://arxiv.org/abs/2307.03172)[[3]](https://dl.acm.org/doi/10.1145/582415.582418)。
- **保护表格边界并写入面包屑路径头，无需重训即可消除四成硬切漏检（`54.0%` 至 `68.4%`）**。固定 512 字硬切会劈断 Markdown 表头并丢失跨页服务主语；改用结构感知递归切分、200 词子块检索回表取 800 词父块，并把 `[服务名 > 章节链]` 拼入每块头部即可显著拉升基础召回[[4]](https://www.anthropic.com/news/contextual-retrieval)。
- **词面 BM25 抓专有符号、归一化向量抓口语改写，靠 $`\mathrm{RRF}(\kappa = 60)`$ 免调参合流（`68.4%` 至 `79.2%`）**。双塔向量易混淆相近错误码 `ERR-5042 / 5041`，BM25 凭逆文档频率与词频饱和精准命中专有符号；切忌裸加量纲不同的原始分，并行跑 `BM25 + HNSW SQ8`（占 `1.68 GB`）后按倒数秩融合，约 `12 ms` 即可把粗池 `Recall@50` 拉至 `95.6%`[[5]](https://www.semanticscholar.org/paper/47ced790a563344efae66588b5fb7fe6cca29ed3)[[6]](https://arxiv.org/abs/1603.09320)[[7]](https://dl.acm.org/doi/10.1145/1571941.1572114)。
- **花 35 ms 跑交叉精排滤除九成陪跑词元，总首字延迟反降七成（`79.2%` 至 `89.0%`）**。对 `76` 篇粗候选单批运行 `0.56B` Cross-Encoder 并设阈值 $`\tau = 0.15`$ ，在将提示词从 `22K` 缩至 `3K` 后，总 `TTFT` 从 `650 ms` 降至 `192 ms` 并拦住 `86.7%` 库外题[[8]](https://arxiv.org/abs/2309.07597)[[9]](https://arxiv.org/abs/1901.04085)。
- **交付高召回系统须锁定字符区间标签与编码器版本契约**。评测标签锚定原始文档字符偏移区间以防重切块报废，离线索引与线上查询锁定同一分词器与 Embedding `model_id`[[10]](https://www.elastic.co/guide/en/elasticsearch/reference/current/specify-analyzer.html)[[11]](https://arxiv.org/abs/2004.04906)[[12]](https://arxiv.org/abs/2401.08281)。

![三级破案将支付网关库 Recall@5 从 54.0% 推至 89.0%](assets/25-retrieval/fig-01.svg)

**与系列其他文档的分工**：向量点积与抽样标准误回顾 [ZTL-01｜数学｜符号、向量与矩阵乘法](./01-matmul.md) 与 [ZTL-02｜数学｜条件概率、softmax 与采样](./02-softmax-sampling.md)，子词切分与 SQ8 量化回顾 [ZTL-07｜模型｜亲手实现分词](./07-tokenizer.md) 与 [ZTL-21｜系统｜用精度换内存要付什么代价](./21-quantization.md)，预填充时延与缓存见第 19、23、24 篇；生成侧溯源与忠实度核验交由 [ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md)，统计检验交由 [ZTL-28｜工程｜先写评测再改系统](./28-eval.md)。

## 第 1 章 · 百万窗口替代不了精准检索

企业级检索增强生成（RAG）把知识问答拆成“先找证据、再开卷作答”两步串行过程[[1]](https://arxiv.org/abs/2005.11401)：**候选窗口之外无事实，关键私有参数一旦没进 Top-$`k`$ 窗口，强行生成只会产出幻觉**。企业支付与结算微服务排障知识库沉淀了 `8.5 万`篇文档、约 `4.2 亿`词元；初代基线 `V0` 按固定 `512` 字硬切成 $`N = 10^6`$ 个切片，仅用 `BGE-M3` 向量取 Top-5 送入 `4×H100` 部署的 `Qwen3-32B`[[8]](https://arxiv.org/abs/2309.07597)，在 500 道冻结评测集（440 道有据题 + 60 道库外题）上端到端准确率仅 `48.0% ± 2.2%`。

### 1.1 长窗口不解决相关性问题

即使新一代长窗模型降低了百万词显存开销[[13]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[14]](https://arxiv.org/abs/2606.19348)[[15]](https://arxiv.org/abs/2607.24653)，把 $`k = 5`$ 扩到 $`k = 100`$ 硬塞十万词仍行不通：

- **私域库总量远超百万窗口，且中间迷失会拉低准确率**。网关库 `4.2 亿`词元是百万窗口的 `420` 倍，几段关键证据夹在数十段无关切片中间会稀释注意力（Lost in the Middle），旧版废弃参数反而拉低准确率[[2]](https://arxiv.org/abs/2307.03172)。
- **动态拼装无法复用前缀缓存，延迟与成本失控**。每条工单召回排列不同，无法命中静态前缀缓存，每次动态冷预填数万词算力与延迟成倍放大。

改造前先明确四笔账门禁：**效果账**要求有据题 `Recall@5 ≥ 85.0%`、库外拦截率 `≥ 80.0%`、端到端准确率 `> 80.0%`；**内存与显存账**要求索引内存 `≤ 16 GB`、精排显存 `≤ 2.0 GB` 且零新增 GPU；**时延与成本账**要求检索加精排 P95 `≤ 60 ms`、总 `TTFT P95 ≤ 300 ms`、千次单价 `≤ $0.42`。

### 1.2 建离线标尺定位根因

端到端答错时，必须先区分“材料没进窗”与“材料进了窗却读错”[[11]](https://arxiv.org/abs/2004.04906)。在原始文档字符区间上标注全库标准证据集 $`R_q`$ （覆盖 `70%` 以上即判命中），四大核心指标定义为[[3]](https://dl.acm.org/doi/10.1145/582415.582418)[[11]](https://arxiv.org/abs/2004.04906)：

```math
\mathrm{Recall}@k = \frac{|R_q \cap \hat{D}_{1:k}|}{|R_q|}, \qquad \mathrm{Precision}@k = \frac{|R_q \cap \hat{D}_{1:k}|}{k}
```

```math
\mathrm{MRR}@k = \frac{1}{|Q|}\sum_{q \in Q}\frac{1}{r_1(q)}, \qquad \mathrm{NDCG}@k = \frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k} = \frac{\sum_{i=1}^{k} (2^{\mathrm{rel}_i} - 1) / \log_2(i + 1)}{\mathrm{IDCG}@k}
```

式中 $`r_1(q)`$ 为首条命中名次，$`\mathrm{rel}_i \in \{0, 1, 2\}`$ 区分核心解、辅助前提与噪声[[3]](https://dl.acm.org/doi/10.1145/582415.582418)。编写评测脚本须严守两条分母准则：`Recall@k` 分母恒为全库标准集大小 $`|R_q|`$ （单点题取 $`k = 5`$ 时 `Precision@5` 满分仅 `20%`）；库外无答案题（$`|R_q| = 0`$ ）剥离单独建桶核算空集拦截率。离线评测器代码如下：

*锁定全库标准集分母 |R_q| 并独立核算无答案空集拦截率的离线评测器*

```python
import math

def evaluate_retrieval(dataset: list[dict], k: int = 5) -> dict:
    recalls, precs, rrs, ndcgs = [], [], [], []
    unans_total, unans_blocked = 0, 0
    for row in dataset:
        gold: dict[str, int] = row["gold_rel"]   # 全库标准证据区间锚点: {span_id: 相关度 1 或 2}
        preds: list[str] = row["pred_ids"][:k]   # 系统返回的前 k 个命中区间 ID
        if len(gold) == 0:                       # |R_q| = 0 库外无答案题独立分桶，严禁混入分母
            unans_total += 1
            unans_blocked += int(len(preds) == 0)
            continue
        hits = [sid for sid in preds if sid in gold]
        recalls.append(len(hits) / len(gold))    # 铁律一：分母恒为全库标注相关集大小 |R_q|
        precs.append(len(hits) / k)              # 分母为固定送模窗口槽位数 k
        rrs.append(next((1.0 / (i + 1) for i, sid in enumerate(preds) if sid in gold), 0.0))
        dcg = sum((2**gold.get(sid, 0) - 1) / math.log2(i + 2) for i, sid in enumerate(preds))
        ideal = sorted(gold.values(), reverse=True)[:k]
        idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    n_ans = len(recalls)
    p_bar = sum(recalls) / n_ans
    se_rec = math.sqrt(p_bar * (1.0 - p_bar) / n_ans)
    return {
        f"Recall@{k}": round(p_bar, 4), f"Recall@{k}_SE": round(se_rec, 4),
        f"Precision@{k}": round(sum(precs) / n_ans, 4), f"MRR@{k}": round(sum(rrs) / n_ans, 4),
        f"NDCG@{k}": round(sum(ndcgs) / n_ans, 4),
        "EmptyBlockRate": round(unans_blocked / max(unans_total, 1), 4),
    }

bench = [
    {"gold_rel": {"pg_v32_err5042": 2, "pg_v32_idemp": 2, "pg_v32_pool": 1, "pg_v32_ttl": 1},
     "pred_ids": ["pg_v32_err5042", "pg_v31_old", "pg_v32_pool", "order_db", "pg_v32_ttl"]},
    {"gold_rel": {"pg_v32_cert": 2}, "pred_ids": ["pg_log_spam", "pg_v32_cert", "pg_v31_old", "order_db", "mq_guide"]},
    {"gold_rel": {}, "pred_ids": []},              # 库外无答案题，相关性阈值成功拦截清空
    {"gold_rel": {}, "pred_ids": ["pg_log_spam"]}, # 库外无答案题，无阈值兜底误放行噪声切片
]
summary = evaluate_retrieval(bench, k=5)
print("q* 单题核对:", evaluate_retrieval(bench[:1], k=5))
print("微型集汇总:", summary)
print("库外题抓取:", round(60 * summary["EmptyBlockRate"]), "题成功拦截")
```

*输出*

```text
q* 单题核对: {'Recall@5': 0.75, 'Recall@5_SE': 0.433, 'Precision@5': 0.6, 'MRR@5': 1.0, 'NDCG@5': 0.6674, 'EmptyBlockRate': 0.0}
微型集汇总: {'Recall@5': 0.875, 'Recall@5_SE': 0.2339, 'Precision@5': 0.4, 'MRR@5': 0.75, 'NDCG@5': 0.6492, 'EmptyBlockRate': 0.5}
库外题抓取: 30 题成功拦截
```

三处防失真细节须在工程仓库中固化：`if len(gold) == 0` 将无答案题剥离到 `unans_blocked` 桶避免除零或污染召回分母；`NDCG@k` 下标用 `math.log2(i + 2)` 且理想序列对全库降序截断前 `k` 项防止越界；同步输出抽样标准误 `se_rec`，确认改版增益跨过两倍标准误才算统计有效。

按网关库示意案例拆解基线 `V0`（有据题 `Recall@5 = 54.0% ± 2.4%`、`Recall@50 = 71.2%`、库外拦截 `0.0%`）的 202 道漏检错题，三类根因排定了后续三章的改造次序：

| V0 漏检死因分桶 | 错题数与占比 | 网关知识库失守现场（以 `q*` 类工单为例） | 对应改造章节与主看标尺 |
|---|---|---|---|
| 头号根因：硬切丢主语断表 | `83` 题（`41.1%`） | 512 字硬切劈开超时表，子块只剩“该服务 200ms”，丢了 `PaymentGateway v3.2` 主语 | 第 2 章（`V0->V1`）：主看 `Recall@5` 基础盘 |
| 二号根因：错误码向量混淆 | `73` 题（`36.1%`） | 纯向量把 `ERR-5042` 与相近码 `ERR-5041 / 5043` 混淆，正解掉到第 19 名以外 | 第 3 章（`V1->V2`）：主看粗池 `Recall@50` |
| 三号根因：多跳单向量粗排 | `46` 题（`22.8%`） | 同时问“超时参数 + 防重扣幂等”，两块证据进 Top-50 却卡在第 14、22 名 | 第 4 章（`V2->V3`）：主看 `NDCG@5` 与 `EmptyBlockRate` |

![锁定全库相关集分母 |Rq|，离线标尺拆出 V0 漏检的三座大山](assets/25-retrieval/fig-02.svg)

> **工程陷阱：按旧切片编号 `chunk_id` 写死黄金标签，一改分块大小评测集就报废**。`chunk_id` 只是临时主键，原始文档字符偏移区间 `(doc_id, start_char, end_char)` 才是恒定锚点；重切块后覆盖标准区间 `70%` 以上即判命中。

## 第 2 章 · 切片保护表头与路径头

`V0` 基线逾四成漏检出在建库时的机械硬切上。无需更换底座模型，回到入库环节修复切片结构即可挽回基础召回[[1]](https://arxiv.org/abs/2005.11401)[[4]](https://www.anthropic.com/news/contextual-retrieval)。

### 2.1 硬切刀下的无头残片

512 字固定切刀滑过 Markdown 宽表会造成三处损坏：**表头与数据行分离**（孤立行丢失列名）、**跨页指代主语丢失**（“该网关”脱离节首 `PaymentGateway v3.2`）与**异构块长稀释句向量**[[16]](https://arxiv.org/abs/1908.10084)。修复首步是**结构感知递归切分**：按标题 -> 自然段 -> 句子自顶向下切分，800 词以内代码块与中小表格整块原子保护，超宽大表跨片切分时在每个分片顶部**自动重贴表头行**，普通段落间仅保留 `10%～15%` 滑动重叠。

### 2.2 父子双层索引与路径头注入

为化解“检索要短而聚焦、生成要上下文完整”的矛盾[[2]](https://arxiv.org/abs/2307.03172)，`V1` 方案结合**父子双层索引**与**面包屑路径头注入**[[4]](https://www.anthropic.com/news/contextual-retrieval)：

- **子块检索、父块生成**：按二级标题切出 `800` 词父块存入键值表，细拆 `200` 词聚焦子块建索引并记录 `parent_id`；线上按 `parent_id` 保序去重回表取完整父块，避免同源兄弟子块占满 Top-5。
- **面包屑路径头双路同步注入**：编码每个子块 $`c_i`$ 前从目录树提取定位前缀 $`h_i`$ （如 `[PaymentGateway v3.2 > 4.2 超时错误码]`）拼出增强切片，同步送入向量编码器与倒排分词器：

```math
\tilde{c}_i = h_i \oplus c_i
```

![父子双层索引加面包屑路径头，把网关库 Recall@5 拉升至 68.4%](assets/25-retrieval/fig-03.svg)

| 分块与索引形态 | 核心切分与语境保留机制 | 网关库离线成本与存储账 | 500 题冻结集 `Recall@5` |
|---|---|---|---|
| V0：512 字机械硬切 | 无视语法树按固定字符截断，无表头与路径保护 | 100 万单层块；解析零耗时 | `54.0%`（断表丢主语漏 83 题） |
| 仅结构感知递归切分 | 顺标题、段落递归切分，保护整表或重贴表头 | 96 万单层块；AST 解析 2 分钟 | `60.2%`（救回断表，深层仍缺服务名） |
| 结构递归 + 父子双层块 | 200 词子块检索，按 `parent_id` 去重返回 800 词父块 | 128 万子向量 + `1.1 GB` 父块键值表 | `63.9%`（匹配更聚焦且送模语境全） |
| V1：父子块 + 路径头注入 | 子块头部写入 `[服务名 > 章节链]`，双路同步建索引 | 路径拼接零算力；重刷向量 18 分钟 | `68.4%`（净增 `+14.4pt`） |

> **工程陷阱：把滑动重叠 Overlap 调到 `50%`，企图替代结构解析与路径头注入**。Overlap 够不到隔了几页的服务名与表头，只会让向量库体积翻倍、Top-5 挤满高度重复的相邻块。应将 Overlap 控在 `10%～15%`，靠路径头前置补主语、靠重贴表头护宽表。

## 第 3 章 · 词面与向量双路 RRF 合流

即便 `V1` 给切片写入完整路径头，纯向量检索查精确编号 `ERR-5042` 时仍容易把它与同小节的 `ERR-5041 / 5043` 混淆[[5]](https://www.semanticscholar.org/paper/47ced790a563344efae66588b5fb7fe6cca29ed3)[[11]](https://arxiv.org/abs/2004.04906)。

### 3.1 两条正交互补的通道

生僻编号被 BPE 拆成子词碎片，经均值池化压进 1024 维单向量后，末尾 `"42"` 与 `"41"` 的差异被章节共性语义淹没[[16]](https://arxiv.org/abs/1908.10084)[[17]](https://arxiv.org/abs/2004.12832)；反之口语“怕重试多扣钱”与规范里的“防止重复扣费”零字面重叠，恰是双塔向量的强项。系统需要两条互补通道：

**第一条通道：稀疏词面倒排（Okapi BM25）锁定精确符号**[[5]](https://www.semanticscholar.org/paper/47ced790a563344efae66588b5fb7fe6cca29ed3)[[18]](https://lucene.apache.org/core/9_12_0/core/org/apache/lucene/search/similarities/BM25Similarity.html)：

```math
\mathrm{BM25}(q, d) = \sum_{w \in q} \mathrm{IDF}(w) \cdot \frac{f(w, d)(k_1 + 1)}{f(w, d) + k_1\!\left(1 - b + b \frac{|d|}{\mathrm{avgdl}}\right)}, \qquad \mathrm{IDF}(w) = \ln\!\left(1 + \frac{N - n(w) + 0.5}{n(w) + 0.5}\right)
```

标准超参取 $`k_1 = 1.2, b = 0.75`$ [[18]](https://lucene.apache.org/core/9_12_0/core/org/apache/lucene/search/similarities/BM25Similarity.html)，罕见错误码获高 IDF 权重，刷屏泛化词受词频饱和与长度惩罚压制；落地须严守**收发分词同构准则**，共用保留连字符的代码分词器[[10]](https://www.elastic.co/guide/en/elasticsearch/reference/current/specify-analyzer.html)（需要词项扩展时也可评估 SPLADE[[19]](https://arxiv.org/abs/2107.05720)）。

**第二条通道：归一化向量配 `HNSW SQ8` 图索引**。余弦训练模型（如 `BGE-M3`）入库与查询须同步做单位球面归一化，点积模型（如 `DPR`）则不强加归一化[[8]](https://arxiv.org/abs/2309.07597)[[11]](https://arxiv.org/abs/2004.04906)。对百万单分片（$`N = 10^6, d = 1024`$ ），FP32 向量需 `4.10 GB`，改建 `HNSW(M=32)` 并启用 `SQ8` 标量量化后向量缩至 `1.02 GB`、多层邻接表占 `0.66 GB`，合计仅 `1.68 GB`（加倒排热缓存 `2.40 GB` 共 `4.08 GB`），`efSearch = 96` 在主机 CPU SIMD 上 `~11 ms` 即可达 `98.5%+` 近邻召回[[6]](https://arxiv.org/abs/1603.09320)[[12]](https://arxiv.org/abs/2401.08281)。

### 3.2 倒数秩融合免调参合流

BM25 分数无上界而余弦分挤在窄区间，切忌原始分裸加。稳健解法是按各路名次做**倒数秩融合（RRF）**[[7]](https://dl.acm.org/doi/10.1145/1571941.1572114)：

```math
\mathrm{RRF}(d) = \sum_{m \in \{\text{lex}, \text{vec}\}} \frac{1}{\kappa + \mathrm{rank}_m(d)}
```

为什么平滑常数推荐固定取 $`\kappa = 60`$，而不取 $`\kappa = 1`$[[7]](https://dl.acm.org/doi/10.1145/1571941.1572114)？若取 $`\kappa = 1`$，第 1 名（`0.500`）与第 3 名（`0.250`）分差悬殊，单路偶然冒头的偏科噪声仍会霸榜。取 $`\kappa = 60`$ 则温和拉平了头部梯度：单路榜首恒得 `0.01639`，而双路前排共识证据（如词面第 1、向量第 3）可得 **`0.03227`**，稳稳压过任何单路偏科项。下方脚本在工单 $`q^*`$ 上复现双路合流：

*网关排障工单 q* 上的 BM25 代码同构倒排 + 归一化向量 + RRF(κ=60) 合流验证*

```python
import math
import numpy as np

# 网关知识库 V1 增强切片（已焊入 PaymentGateway v3.2 路径头；完整回答 q* 需集齐 err5042 与 idemp）
CORPUS = [
    ("pg_v32_err5042", ["paymentgateway", "v3.2", "err-5042", "清算通道", "读超时", "max_retry", "backoff"]),
    ("pg_v32_err5041", ["paymentgateway", "v3.2", "err-5041", "商户公钥", "签名失败", "核对证书"]),
    ("pg_v32_pool",    ["paymentgateway", "v3.2", "高并发", "连接池", "指数退避", "空闲重置"]),
    ("order_db",       ["orderservice", "mysql", "主从延迟", "只读实例", "降级开关"]),
    ("pg_v32_idemp",   ["paymentgateway", "v3.2", "idempotency-key", "幂等规范", "网络重试", "防止重复扣费"]),
]
EMB = {  # 模拟双塔向量：难区分 5042/5041(err5042 掉到第3)，但精准对齐“怕重试多扣钱 <-> 防止重复扣费”(idemp 排第1)
    "pg_v32_err5042": [0.60, 0.52, 0.32, 0.05], "pg_v32_err5041": [0.65, 0.58, 0.30, 0.05],
    "pg_v32_pool":    [0.76, 0.22, 0.45, 0.08], "order_db":       [0.10, 0.08, 0.05, 0.96],
    "pg_v32_idemp":   [0.56, 0.15, 0.88, 0.04],
}

def bm25_search(q_tokens: list[str], k1: float = 1.2, b: float = 0.75) -> list[str]:
    avgdl = sum(len(toks) for _, toks in CORPUS) / len(CORPUS)
    hits = {}
    for cid, toks in CORPUS:
        score = 0.0
        for w in q_tokens:
            df = sum(1 for _, dt in CORPUS if w in dt)
            if df == 0 or w not in toks:
                continue
            idf = math.log(1.0 + (len(CORPUS) - df + 0.5) / (df + 0.5))
            tf = toks.count(w)
            score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * len(toks) / avgdl))
        if score > 0.0:
            hits[cid] = score
    return [cid for cid, _ in sorted(hits.items(), key=lambda x: -x[1])]

def dense_search(q_vec: list[float]) -> list[str]:
    qv = np.asarray(q_vec, dtype=np.float64) / np.linalg.norm(q_vec)
    sims = {cid: float(qv @ (np.asarray(v) / np.linalg.norm(v))) for cid, v in EMB.items()}
    return [cid for cid, _ in sorted(sims.items(), key=lambda x: -x[1])]

def rrf_fuse(rankings: list[list[str]], kappa: int = 60) -> list[tuple[str, float]]:
    fused = {}
    for r_list in rankings:
        for rank_idx, cid in enumerate(r_list, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (kappa + rank_idx)
    return sorted(fused.items(), key=lambda x: -x[1])

lex_res = bm25_search(["paymentgateway", "v3.2", "err-5042", "读超时", "怕重试多扣钱"])
vec_res = dense_search([0.60, 0.35, 0.72, 0.02])
rrf_res = rrf_fuse([lex_res, vec_res], kappa=60)
print("BM25 排序:", lex_res, "| Dense 前3:", vec_res[:3])
print("RRF Top-3:", [(c, round(s, 5)) for c, s in rrf_res[:3]])
print("双路共识:", rrf_res[0][0], "与", rrf_res[1][0], "稳居前二")
```

*输出*

```text
BM25 排序: ['pg_v32_err5042', 'pg_v32_err5041', 'pg_v32_pool', 'pg_v32_idemp'] | Dense 前3: ['pg_v32_idemp', 'pg_v32_pool', 'pg_v32_err5042']
RRF Top-3: [('pg_v32_err5042', 0.03227), ('pg_v32_idemp', 0.03202), ('pg_v32_pool', 0.032)]
双路共识: pg_v32_err5042 与 pg_v32_idemp 稳居前二
```

逐段拆解这份 40 行混合检索内核，三处关键代码对应着三条线上契约。先看 `bm25_search` 中的平滑逆文档频率公式。对数内部额外加 `1.0` 保证了哪怕高频服务名出现在多半切片里，IDF 依然严格非负，绝不会像老版公式那样算出负分倒扣相关性。同时分词输入完整保留了连字符词项 `"err-5042"`，使 `pg_v32_err5042` 在词面路稳居榜首。

再看 `dense_search` 与 `rrf_fuse` 的互补合流。向量路先对查询与库向量同步除以二范数做球面归一化，跨过字面鸿沟把“防止重复扣费”的 `pg_v32_idemp` 推上向量第 1 名。随后 `rrf_fuse` 从 `start = 1` 起累加名次倒数。`err5042` 获 `0.03227` 分，`idemp` 获 `0.03202` 分，错码噪声 `err5041` 则被挤出前排，两块核心证据双双稳居前二。

![BM25 锁死错误码与向量泛化同义互补，RRF 把候选池推至 95.6%](assets/25-retrieval/fig-04.svg)

上线双路 RRF（`V2`）后，并发查询加归并约 `12 ms`，粗池 `Recall@50` 升至 `95.6% ± 1.0%`，`Recall@5` 升至 `79.2% ± 1.9%`。

> **工程陷阱：升级 Embedding 模型后只换线上查询编码器，不重刷历史 HNSW 向量库**。不同代际模型的向量空间存在正交旋转差异，跨代内积失去几何意义，召回率会陡降至随机水平。必须强校验 `embedding_model_id`，新建蓝绿索引重刷全库后再原子切流。

## 第 4 章 · 交叉精排砍噪省延迟

在 `V2` 方案下，`95.6%` 的证据已进 `76` 篇粗候选池，但截取前 5 名仍有 `16.4%` 落在门外；若把前 50 篇（约 `22,000` 词）硬塞进 `Qwen3-32B`，总 `TTFT` 飙升至 `650 ms` 且中间迷失使准确率降回 `69.2%`。

### 4.1 双塔向量的信息瓶颈

双塔编码器必须在看不到提问时把整块压缩为单一向量，因而容易抹平“当前允许 vs 已在 v3.2 废止”这类跨词否定，也让多跳辅助切片难以单路突围[[9]](https://arxiv.org/abs/1901.04085)[[17]](https://arxiv.org/abs/2004.12832)。在粗候选下方挂载轻量**交叉编码重排器**（如 `0.56B` `BGE-Reranker-v2-m3`[[8]](https://arxiv.org/abs/2309.07597)[[9]](https://arxiv.org/abs/1901.04085)），将查询与切片拼接后逐层算全量交叉注意力：

```math
x_i = [\mathrm{CLS}] \oplus q \oplus [\mathrm{SEP}] \oplus d_i \oplus [\mathrm{SEP}], \qquad s_i = \sigma\!\left(\mathbf{w}^\top \mathbf{h}_{[\mathrm{CLS}]}(x_i)\right)
```

校准后的精排分 $`s_i \in (0, 1)`$ 既能把 `v3.1` 废止公告压至 `0.03`、把跨词对齐的幂等规范推上 `0.91`，也能通过验证集标定底线阈值（如 $`\tau = 0.15`$ ）拦截库外题（低于阈值一律剔除、全低则返回空集触发拒答）；若遇 `< 10 ms` 极速场景可折中选用晚期交互 `ColBERT`[[17]](https://arxiv.org/abs/2004.12832)。

### 4.2 两阶段漏斗的时延算账

- **显存共生账**：`0.56B` 精排器 FP16 常驻仅 `1.12 GB`，直接共生在现有推理卡富余显存内，零新增 GPU[[8]](https://arxiv.org/abs/2309.07597)。
- **精排耗时账**：仅对 `76` 篇增强子块单批打包加动态填充推理，总算力约 `40.9 TFLOPs`，单卡约 `35 ms`。
- **下游预填充净省账**：Top-5 去重回表取父块仅约 `3,000` 词元，较硬塞 Top-50（`22,000` 词）缩减 `86.4%`，预填充耗时从 `638 ms` 骤降至 `145 ms`，端到端总 `TTFT` 反降 `70%` 至 `192 ms`。

![花 35 ms 交叉精排砍掉九成陪跑词元，总首字延迟反降 70%](assets/25-retrieval/fig-05.svg)

| 候选入模取舍方案 | 送入 `Qwen3-32B` 词元数 | 集群内 P95 时延拆解（TTFT） | 检索与端到端效果 |
|---|---|---|---|
| V2 直截 Top-5（无精排） | 约 `3,100` 词元 | 召回 `12 ms` + 预填 `148 ms` = `160 ms` | `Recall@5 = 79.2%`；端到端 `73.6%` |
| V2 硬塞 Top-50（靠长窗） | 约 `22,000` 词元 | 召回 `12 ms` + 预填 `638 ms` = `650 ms`（超标） | `Recall@50 = 95.6%`；端到端跌至 `69.2%` |
| V3 交叉精排 + 阈值留 Top-5 | 约 `3,000` 词元（库外题为 `0`） | 召回 `12 ms` + 精排 `35 ms` + 预填 `145 ms` = `192 ms` | `Recall@5 = 89.0%`；空集拦截 `86.7%`；端到端 `82.4%` |

> **工程陷阱：拿 800 词父块喂给默认 `max_length=512` 的精排器，导致尾部核心参数被静默截断**。应对带路径头的 `200` 词子块跑精排再回表取父块；若排长块须显式设 `max_length=1024`。

## 第 5 章 · V0 到 V3 四笔账总收口、核对清单与自测

本章归档支付网关排障库 `V0 -> V3` 四代演进总账（案例数字为建模示意场景；跨公网抖动未计入）、8 项上线核对清单与 5 道定量自测题[[1]](https://arxiv.org/abs/2005.11401)[[8]](https://arxiv.org/abs/2309.07597)。线上值班须紧盯 `rerank_empty_rate`（日常稳态 `10%～14%`，飙破 `35%` 多半是分词或索引异常）。

### 5.1 三级演进证据总表与上线核对清单

![网关知识库 V0 到 V3 阶梯破案：Recall@5 达 89% 且成本降 64%](assets/25-retrieval/fig-06.svg)

| 四笔账核验维度 | V0 初代基线（硬切 + 纯向量） | V1 切块改造（父子 + 路径头） | V2 双路合流（BM25 + RRF） | V3 投产定案（交叉精排 + 阈值） |
|---|---|---|---|---|
| 效果账（500 题） | `Recall@5 = 54.0%`<br>`Recall@50 = 71.2%`<br>端到端 `48.0%` | `Recall@5 = 68.4%`<br>`Recall@50 = 83.6%`<br>端到端 `62.8%` | `Recall@5 = 79.2%`<br>`Recall@50 = 95.6%`<br>端到端 `73.6%` | `Recall@5 = 89.0% ± 1.5%`<br>空集拦截 `86.7%`<br>端到端 `82.4% ± 1.7%` |
| 内存与显存账 | FP32 向量 `4.10 GB`<br>新增显存 `0 GB` | HNSW SQ8 `2.15 GB`<br>父块表 `1.10 GB` | 向量 + 父块 `3.25 GB`<br>ES 倒排 `2.40 GB` | 总内存 `5.65 GB`（`≤16 GB`）<br>精排显存 `1.12 GB`（零新卡） |
| 时延账（集群内 P95） | `28 + 135 = 163 ms` | `11 + 149 = 160 ms` | `12 + 148 = 160 ms` | `12 + 35 + 145 = 192 ms` |
| 成本与监控证据 | `$0.42 / 千次` | `$0.41 / 千次` | `$0.41 / 千次`（硬塞 Top-50 为 `$1.08`） | `$0.39 / 千次`（省 `64%`）；监控 `rerank_empty_rate` |

> **上线核对清单：高召回混合检索系统上线前必查 8 项**
>
> - **字符偏移区间标注与分母准则**：锚定文档字符区间，锁定 $`|R_q|`$ 作 `Recall@k` 分母，无答案题单算拦截率[[3]](https://dl.acm.org/doi/10.1145/582415.582418)。
> - **表格原子保护与重贴表头**：整块保护代码与中小表格，跨页宽表每片重贴表头。
> - **面包屑路径头双路同步注入**：向量编码器与 BM25 倒排同步写入定位前缀[[4]](https://www.anthropic.com/news/contextual-retrieval)。
> - **子块检索与父块回表解耦**：`200` 词子块检索精排，按 `parent_id` 去重回表取 `800` 词父块。
> - **BM25 收发分词严格同构**：离线建库与线上查询共用保留连字符的代码分词器[[10]](https://www.elastic.co/guide/en/elasticsearch/reference/current/specify-analyzer.html)。
> - **向量归一化与版本契约锁定**：度量对齐训练损失，强校验 `embedding_model_id`[[11]](https://arxiv.org/abs/2004.04906)[[12]](https://arxiv.org/abs/2401.08281)。
> - **免调参 RRF 跨量纲合流**：停用原始分裸加，统一采用 $`\mathrm{RRF}(\kappa = 60)`$ [[7]](https://dl.acm.org/doi/10.1145/1571941.1572114)。
> - **精排窗口防截断与阈值兜底**：窗口覆盖待排长度，设定底线阈值过滤噪声[[9]](https://arxiv.org/abs/1901.04085)。

### 5.2 自测题与参考解析

**自测题 1（网关评测分母准则与 NDCG@5 手算）**。网关题 $`q_a`$ 在全库有 2 处核心证据（相关度 `2`），Top-5 相关度序列 `[0, 2, 0, 0, 2]`。求 `Recall@5`、`Precision@5`、`RR@5` 与 `NDCG@5`；单点题居首时 `Precision@5` 是多少？

**参考解析**：`Recall@5 = 100.0%`，`Precision@5 = 40.0%`，`RR@5 = 0.500`，`NDCG@5 = 3.0533 / 4.8928 ≈ 0.6240`；单证据题居首时 `Precision@5 = 20.0%`。

**自测题 2（BM25 稀缺错误码与日志刷屏饱和对比）**。取 $`k_1 = 1.2, b = 0.75`$ ，`err-5042` 的 $`\mathrm{IDF} = 8.5`$ 、`timeout` 的 $`\mathrm{IDF} = 1.5`$ 。子块 A 等于均长两词各现 1 次，子块 B 为 2 倍均长不含错误码但连刷 50 次 `timeout`。求两块得分。

**参考解析**：子块 A 总分 `10.000`；子块 B 得分仅 `3.167`。

**自测题 3（RRF 双路共识逆转偏科榜首）**。取 $`\kappa = 60`$ ，切片 X 仅 BM25 第 1，切片 Y 在 BM25 第 5、向量第 3。求两者 RRF 得分。

**参考解析**：X 得 `0.01639`，Y 得 `1/65 + 1/63 ≈ 0.03126`，稳居榜首。

**自测题 4（千万级向量库 HNSW SQ8 内存上限核算）**。$`N = 10^7, d = 1024`$ ，`HNSW(M=32)` 图指针 `660 B/点`，对比 FP32 与 SQ8 常驻内存。

**参考解析**：图指针 `6.60 GB`；FP32 合计 `47.56 GB`，SQ8 仅 `16.84 GB`。

**自测题 5（精排瘦身对 TTFT 的盈亏平衡线）**。`Qwen3-32B` 预填 `29 ms/K`，Top-50（`22K`）瘦身至 Top-5（`3K`），精排低于多少毫秒即净省延迟？

**参考解析**：硬塞 `638 ms` 瘦身至 `87～145 ms`，只要精排耗时低于 `493 ms` 即净省总延迟。

### 5.3 接下来的问题在哪

复盘剩余 `17.6%` 错题时，近一半错题中正确的《`PaymentGateway v3.2` 手册》已排在 Top-5 前列送进提示词，生成模型却仍张冠李戴、边缘超纲硬编，甚至在错句后工整挂上角标 `[1]`。下一篇 [ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md) 接棒 RAG 后半段，建立上下文隔离、诚实拒答与忠实度核验门禁。

### 5.4 诚实清单与修订记录

**诚实清单**：

1. 案例中的各阶段召回率、集群内 P95 耗时与千次成本均为教学建模示意参数，跨公网抖动及不同业务库需以目标环境独立实测为准。
2. 精排阈值 $`\tau = 0.15`$ 依赖具体分布标定，高风险业务需在独立验证集上重扫工作点曲线。
3. 向量库首次冷建库耗时未计入，仅统计重刷开销。

**修订记录**：`2026-11-19` 规范标题与事实账；`2026-12-19` 明确建模示意与脚本实算边界，清理模板化过渡块。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Lewis, P. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020, arXiv:2005.11401 [arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)

[2] Liu, N. F. et al. Lost in the Middle: How Language Models Use Long Contexts. TACL 2024, arXiv:2307.03172 [arxiv.org/abs/2307.03172](https://arxiv.org/abs/2307.03172)

[3] Järvelin, K. and Kekäläinen, J. Cumulated Gain-Based Evaluation of IR Techniques. ACM TOIS 20(4) (2002) [dl.acm.org/doi/10.1145/582415.582418](https://dl.acm.org/doi/10.1145/582415.582418)

[4] Anthropic. Introducing Contextual Retrieval. Anthropic Engineering Blog (2024) [www.anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval)

[5] Robertson, S. and Zaragoza, H. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval 3(4) (2009) [www.semanticscholar.org/paper/47ced790a563344efae66588b5fb7fe6cca29ed3](https://www.semanticscholar.org/paper/47ced790a563344efae66588b5fb7fe6cca29ed3)

[6] Malkov, Y. A. and Yashunin, D. A. Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs. IEEE TPAMI 2018, arXiv:1603.09320 [arxiv.org/abs/1603.09320](https://arxiv.org/abs/1603.09320)

[7] Cormack, G. V., Clarke, C. L. A. and Buettcher, S. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009 [dl.acm.org/doi/10.1145/1571941.1572114](https://dl.acm.org/doi/10.1145/1571941.1572114)

[8] Xiao, S. et al. C-Pack: Packed Resources For General Chinese Embeddings. SIGIR 2024 (2024) [arxiv.org/abs/2309.07597](https://arxiv.org/abs/2309.07597)

[9] Nogueira, R. and Cho, K. Passage Re-ranking with BERT. arXiv:1901.04085 (2019) [arxiv.org/abs/1901.04085](https://arxiv.org/abs/1901.04085)

[10] Elasticsearch. Specify an analyzer (index and search analyzers). Elasticsearch Reference [www.elastic.co/guide/en/elasticsearch/reference/current/specify-analyzer.html](https://www.elastic.co/guide/en/elasticsearch/reference/current/specify-analyzer.html)

[11] Karpukhin, V. et al. Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020, arXiv:2004.04906 [arxiv.org/abs/2004.04906](https://arxiv.org/abs/2004.04906)

[12] Johnson, J., Douze, M. and Jégou, H. The Faiss library. arXiv:2401.08281 (2024) [arxiv.org/abs/2401.08281](https://arxiv.org/abs/2401.08281)

[13] Qwen Team. Qwen3.8-27B Model Card and Configuration. Hugging Face (2026) [huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

[14] DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. arXiv:2606.19348 (2026) [arxiv.org/abs/2606.19348](https://arxiv.org/abs/2606.19348)

[15] Kimi Team. Kimi K3: Open Frontier Intelligence. arXiv:2607.24653 (2026) [arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

[16] Reimers, N. and Gurevych, I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019, arXiv:1908.10084 [arxiv.org/abs/1908.10084](https://arxiv.org/abs/1908.10084)

[17] Khattab, O. and Zaharia, M. ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT. SIGIR 2020, arXiv:2004.12832 [arxiv.org/abs/2004.12832](https://arxiv.org/abs/2004.12832)

[18] Apache Lucene. BM25Similarity, Lucene 9.12.0 core API [lucene.apache.org/core/9_12_0/core/org/apache/lucene/search/similarities/BM25Similarity.html](https://lucene.apache.org/core/9_12_0/core/org/apache/lucene/search/similarities/BM25Similarity.html)

[19] Formal, T., Piwowarski, B. and Clinchant, S. SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking. SIGIR 2021, arXiv:2107.05720 [arxiv.org/abs/2107.05720](https://arxiv.org/abs/2107.05720)

---

本章代码：[`25-retrieval/`](../25-retrieval/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/25-retrieval.ipynb) · 上一章：[ZTL-24｜系统｜长上下文与混合专家怎样改变账单](./24-long-context-moe.md) · [目录](./README.md) · 下一章：[ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md)
