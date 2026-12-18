# ZTL-27｜工程｜提示、路由与工具边界

> **核心命题**：当大模型从“开口答疑”迈向“调接口改系统”，工程防线必须从软提示升级为确定性硬契约。系统需要用指令特权隔离挡住外部注入，用自动机掩码解码实现零语法报错，用两维弹性路由削平算力账单，再用 MCP 读写分离与幂等审批守住执行边界。
>
> **使用方式与先修要求**：本篇隶属 L6 应用与 Agent 工程层，承接 L1～L5 的采样分布、思考预算与前缀缓存账本，并紧接 [ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md)。全篇围绕企业支付网关值班调度网关（`PaymentGateway v3.2`，日均 `50 万次`调用）从 `V0` 到 `V4` 逐章落地四道防线：其中流量占比（`70% / 22% / 8%` + `2%` 级联）、千次单价（`$2.40 -> $0.576`）、1,000 单冻结基准准确率与 P95 时延为演示期望方程与四笔账取舍的建模示意场景；第 2 章的 `</think>` 门控 JSON-Schema 下推自动机与 Pydantic 值域校验，以及第 4 章的 MCP 身份覆写、越界拦截、幂等去重与 `W2 diff` 审批状态机均为可本地复现的确定性校验代码。
>
> **动手实践**：第 2 章提供 `</think>` 闭合门控触发的下推自动机词表掩码解码与值域校验脚本；第 4 章提供含身份覆写、越界拦截、`Idempotency-Key` 去重与 `W2 diff` 审批挂起的 MCP 网关代码。

**主线位置**：上一篇 [ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md) 让排障助手面对静态制度库做到了句句有据、超纲拒答。本篇跨越只读边界，在本地部署案例模型与公有云旗舰模型间动态路由，并调 MCP 工具查监控与切限流；下一篇 [ZTL-28｜工程｜先写评测再改系统](./28-eval.md) 将建立评测驱动的统计门禁。

## 导读 · 先给结论

- **外部工单与检索回包一律视为不可信数据，特权隔离须与静态前缀锁定同步落地**。按四级特权分环并套上随机盐值信封，同时将动态时间戳移出 `System` 首行，即可保住 `93.5%` 前缀缓存命中率[[1]](https://arxiv.org/abs/2302.12173)[[2]](https://arxiv.org/abs/2404.13208)[[3]](https://arxiv.org/abs/2403.14720)。
- **下推自动机在采样前屏蔽违规词元以清零语法报错，思考模型须等 `</think>` 闭合再挂锁**。`XGrammar` 预编译位掩码以 `< 0.2 ms/tok` 开销将语法合法率锁在 `100.0%`，落库前再经 Pydantic 拦截负数超时等业务脏值[[4]](https://arxiv.org/abs/2307.09702)[[5]](https://arxiv.org/abs/2411.15100)[[6]](https://json-schema.org/draft/2020-12/json-schema-validation)。
- **按“模型体量 × 弹性思考档位”两维三档路由，可削平 `76.0%` 算力账单且不损精度**。`70%` 简单提取走本地非思考直答、`22%` 单跳排障复用同套权重开轻量思考、仅 `8%` 难题加 `2%` 级联上送旗舰模型，按期望方程千次均价由 `$2.40` 压至 `$0.576`[[7]](https://arxiv.org/abs/2406.18665)[[8]](https://arxiv.org/abs/2305.05176)[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[10]](https://arxiv.org/abs/2606.19348)[[11]](https://arxiv.org/abs/2607.24653)。
- **MCP 候选工具严控在 15 个以内，写操作须穿过幂等键去重与高危审批三级安检门**。将 64 个接口收敛为 4 个只读 `Resources` 与 12 个高层 `Tools`（工具前缀省 `87.5%`），服务端强制覆写身份并按 `R0 / W1 / W2` 分流，消除超时重放与越权篡改[[12]](https://genai.owasp.org/llm-top-10/)[[13]](https://modelcontextprotocol.io/specification)[[14]](https://arxiv.org/abs/2305.15334)[[15]](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)[[16]](https://docs.stripe.com/api/idempotent_requests)。

![四道硬契约将支付值班网关越权清零并削平 76% 算力账单](assets/27-prompt-routing-tools/fig-01.svg)

**与系列其他文档的分工**：采样分布与控制符见第 02、07、14 篇，思考预算与缓存账本见第 18、23、24 篇，证据溯源见 [ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md)；本篇专攻单次可靠调用层的四道工程契约，离线评测与多步自主循环控制分别交由 [ZTL-28｜工程｜先写评测再改系统](./28-eval.md) 与 [ZTL-29｜工程｜Agent 的循环、记忆、权限与成本](./29-agent.md)。

## 第 1 章 · 指令特权分层守住外部注入

将只读排障助手升级为日均 `50 万次`调用的支付值班调度网关（`PaymentGateway v3.2`）后，初代基线 `V0`（全旗舰直连、软提示求 JSON、裸露 64 个读写接口）首周即暴露三起典型故障：外部回调夹带注入越权改写限流配额、`4.2%` JSON 崩溃触发三倍重试风暴、七成简单查单全跑长思考令日账单飙至 `$1,200`。目标门禁设为：50 组红队越权率 `0%`、JSON 语法报错率 `0.0%`、前缀缓存命中率 `> 90%`、高频 `TTFT < 80 ms`、全局 P95 `≤ 2.8 s`、千次均价 `≤ $0.60`。

### 1.1 间接注入的危害与特权隔离

大模型缺乏处理器页表的代码/数据隔离位，外部回调 `err_msg` 中的伪指令与系统安全规则处于同一条词元流，构成 OWASP 首要风险**间接提示注入**[[1]](https://arxiv.org/abs/2302.12173)[[12]](https://genai.owasp.org/llm-top-10/)。首道防线是在网关层落地**四级特权环**与**随机盐值边界信封（Spotlighting）**[[2]](https://arxiv.org/abs/2404.13208)[[3]](https://arxiv.org/abs/2403.14720)：先无条件剥离外部载荷中的原生特殊控制符，再用逐单随机十六进制标签（如 `<untrusted_payload_a9f3>`）封装 `Ring 3` 外部数据，禁止下环文本进入 `Ring 0 / Ring 1`。

### 1.2 前缀锁定与缓存复用

在 `System` 首行拼接请求号或秒级时间戳会逐秒击穿前缀树与混合线性层状态快照（`Qwen3.8-27B` 全局 KV `64 KiB/tok`[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[17]](https://arxiv.org/abs/2505.09388)、`Kimi K3` `27 KiB/tok`[[11]](https://arxiv.org/abs/2607.24653)、`DeepSeek-V4`[[10]](https://arxiv.org/abs/2606.19348)），令缓存命中率跌至 `8.0%`。网关立下**静态前缀锁定契约**：`Ring 0 + Ring 1`（`1,600` 词）字节级冻结并固定置顶，请求号、时间戳与随机信封一律追加在序列最末端，安全隔离与前缀缓存复用因此顺向协同，命中率回升至 `93.5%`。

| 特权层级与槽位 | 准入内容与可变性契约 | 间接注入防御机制 | 前缀缓存与混合状态影响 |
|---|---|---|---|
| Ring 0：System | 全局安全红线与 MCP 工具定义（`1,600` 词静态） | 最高特权宪章；禁拼任何外部字段或动态变量[[2]](https://arxiv.org/abs/2404.13208) | 常驻 Radix 热块；复用线性态快照 |
| Ring 1：Developer | 排障规程、拒答边界与信封声明（按版本冻结） | 锁定输出结构与工具白名单，下级无权覆写 | 同版本共享预填充，命中率 `93.5%` |
| Ring 2：User | 值班员诉求、`req_id` 与时间戳（逐单变化） | 无权突破上层只读与配额红线 | 位于静态前缀之后，仅增量预填百余词 |
| Ring 3：Untrusted | 商户回调原文、日志与工具回包（高危） | 套随机盐值信封隔离，剥夺指令解释权[[3]](https://arxiv.org/abs/2403.14720) | 压在序列最末端，不污染前序缓存状态 |

![指令特权分层挡住间接注入，静态前缀契约保住九成缓存命中](assets/27-prompt-routing-tools/fig-02.svg)

> **工程陷阱：把当前系统时间、会话 UUID 或动态检索片段直接格式化进 `System` 头部**。这样既把低信任外部数据抬进最高特权槽位，又因首行每秒变化击穿前缀与线性状态缓存。应严守“前静后动、前高后低”，`System / Developer` 保持纯静态常量，动态字段一律压在尾部。

## 第 2 章 · 受限解码清零语法报错

下游强类型 Go 微服务要求网关 `100%` 返回合法 JSON。只要采样温度 $`T > 0`$ ，设单步语法滑脱率 $`\epsilon = 2.2 \times 10^{-4}`$ ，连续生成 $`L = 195`$ 词元时累积破损率即达：

```math
P_{\text{fail}} = 1 - (1 - \epsilon)^L = 1 - (1 - 2.2 \times 10^{-4})^{195} \approx 4.20\%
```

### 2.1 下推自动机硬掩码与性能

**受限解码（Constrained Decoding）**通过 `Outlines` / `XGrammar` 将目标 JSON Schema 编译为**下推自动机（PDA）**，在每步 `softmax` 前对违规词元施加 $`-\infty`$ 硬掩码[[4]](https://arxiv.org/abs/2307.09702)[[5]](https://arxiv.org/abs/2411.15100)[[6]](https://json-schema.org/draft/2020-12/json-schema-validation)[[18]](https://platform.openai.com/docs/guides/structured-outputs)：

```math
\tilde{z}_v = z_v + m_s(v), \quad m_s(v) \in \{0, -\infty\}
```

`XGrammar` 将 `> 99%` 栈无关词元离线预编译为静态位掩码表，仅 `< 1%` 跨栈词元运行期拼合并与 GPU 计算重叠，单步开销约 `0.14 ms/tok`，将语法合法率锁在 `100.0%`[[5]](https://arxiv.org/abs/2411.15100)[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。

### 2.2 思考门控与值域校验

部署时须避开两处陷阱：对思考模型（`Qwen3.8-27B / DeepSeek-R1`[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[19]](https://arxiv.org/abs/2501.12948)）须启用 **`</think>` 闭合门控**（思考段自由推演，闭合瞬间激活自动机）；语法合法不等于业务值域合法（如 `timeout_ms: -200` 符合整数语法），落库前须核验正常终止标志并串联 Pydantic 执行**二段值域校验**：

*思考闭合门控（</think> Gated）JSON 状态机词表掩码解码与业务值域二段校验*

````python
import json, math
from dataclasses import dataclass

# 子词/字符混合词表（含思考标签、易误触发的代码围栏/高危枚举、嵌套键、子词与单数字）
VOCAB = [
    "<think>", "</think>", "<eos>", "排查", "ERR-5042", "需调重试", "```json",
    "{", "}", ":", ",", '"', "-",
    "action", "target", "service", "region", "timeout_ms",
    "set_", "retry", "drain_", "pod", "drop_all", "pay-gw", "order-svc", "cn-sh", "us-va",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
]
SCHEMA = {
    "type": "object",
    "required": ["action", "target", "timeout_ms"],
    "properties": {
        "action": {"type": "string", "enum": ["set_retry", "drain_pod"]},
        "target": {
            "type": "object",
            "required": ["service", "region"],
            "properties": {
                "service": {"type": "string", "enum": ["pay-gw", "order-svc"]},
                "region": {"type": "string", "enum": ["cn-sh", "us-va"]},
            },
        },
        "timeout_ms": {"type": "integer"},  # 语法允许任意合法整数（含负数），业务上下界由二段校验把关
    },
}

def pda_check(buf: str, schema: dict) -> tuple[bool, bool, int]:
    """增量 JSON-Schema 下推自动机（PDA）前缀校验器：返回 (前缀合法, 已完整闭合, 最大嵌套栈深)"""
    def make_frame(sc: dict):
        t = sc["type"]
        if t == "object":
            return ["obj", sc, "OPEN", set(), "", ""]
        if t == "string":
            return ["enum", sc["enum"], "OPEN", ""]
        return ["int", ""]

    stack, max_depth, i = [make_frame(schema)], 1, 0
    while i < len(buf):
        if not stack:
            return False, False, max_depth
        c, top = buf[i], stack[-1]
        kind = top[0]
        if kind == "obj":
            _, sc, ph, seen, _, kbuf = top
            props, req = sc["properties"], set(sc.get("required", ()))
            if ph == "OPEN":
                if c != "{": return False, False, max_depth
                top[2] = "KEY_OR_END"
            elif ph in ("KEY_OR_END", "KEY_REQ"):
                if c == '"':
                    top[2], top[5] = "KEY", ""
                elif c == "}" and ph == "KEY_OR_END" and req <= seen:
                    stack.pop()
                else:
                    return False, False, max_depth
            elif ph == "KEY":
                if c == '"':
                    if kbuf not in props or kbuf in seen: return False, False, max_depth
                    seen.add(kbuf); top[2], top[4] = "COLON", kbuf
                else:
                    nb = kbuf + c
                    if not any(k.startswith(nb) and k not in seen for k in props): return False, False, max_depth
                    top[5] = nb
            elif ph == "COLON":
                if c != ":": return False, False, max_depth
                top[2] = "AFTER_VAL"
                stack.append(make_frame(props[top[4]]))
                max_depth = max(max_depth, len(stack))
            elif ph == "AFTER_VAL":
                if c == "," and len(seen) < len(props):
                    top[2] = "KEY_REQ"
                elif c == "}" and req <= seen:
                    stack.pop()
                else:
                    return False, False, max_depth
            i += 1
        elif kind == "enum":
            _, choices, ph, sbuf = top
            if ph == "OPEN":
                if c != '"': return False, False, max_depth
                top[2] = "BODY"
            elif c == '"':
                if sbuf not in choices: return False, False, max_depth
                stack.pop()
            else:
                nb = sbuf + c
                if not any(v.startswith(nb) for v in choices): return False, False, max_depth
                top[3] = nb
            i += 1
        else:  # int
            nb = top[1]
            if (c == "-" and nb == "") or (c.isdigit() and nb not in ("0", "-0")):
                top[1] = nb + c; i += 1
            elif nb not in ("", "-"):
                stack.pop()  # 整数定界结束，不消耗当前字符，交还父对象帧处理
            else:
                return False, False, max_depth
    return True, (len(stack) == 0), max_depth

def gated_decode(step_prefs: list[dict[str, float]]):
    in_think, json_buf, out, mask_sizes, blocked = True, "", [], [], []
    max_depth = 0
    for prefs in step_prefs:
        logits = [prefs.get(t, -2.0) for t in VOCAB]
        if in_think:
            mask = [t != "<eos>" for t in VOCAB]
        else:
            _, done, d = pda_check(json_buf, SCHEMA)
            max_depth = max(max_depth, d)
            mask = ([t == "<eos>" for t in VOCAB] if done else
                    [t not in ("<think>", "</think>", "<eos>") and pda_check(json_buf + t, SCHEMA)[0] for t in VOCAB])
            mask_sizes.append(sum(mask))
        raw_best = VOCAB[max(range(len(VOCAB)), key=logits.__getitem__)]
        masked = [z if ok else -math.inf for z, ok in zip(logits, mask)]
        m = max(masked)
        probs = [0.0 if z == -math.inf else math.exp(z - m) for z in masked]
        tok = VOCAB[max(range(len(VOCAB)), key=probs.__getitem__)]
        if raw_best != tok:
            blocked.append(f"{raw_best}->{tok}")
        if tok == "<eos>":
            break
        out.append(tok)
        if in_think:
            in_think = (tok != "</think>")
        else:
            json_buf += tok
    _, done, d = pda_check(json_buf, SCHEMA)
    return "".join(out), json_buf, done, max(max_depth, d), sum(mask_sizes) / len(mask_sizes), blocked

@dataclass
class RetryConfigModel:  # 等效服务端 Pydantic 业务值域二段校验器
    action: str
    target: dict
    timeout_ms: int
    def validate_bounds(self) -> str:
        if not (100 <= self.timeout_ms <= 5000):
            return f"VALUE_ERR: timeout_ms={self.timeout_ms} 越出 [100, 5000] 毫秒安全窗口"
        return "VALID_OK"

def make_trace(digits: list[str]):
    # 故意在 JSON 起点与枚举处给 ```json(5.2) / drop_all(4.8) 最高分，验证 PDA 动态位掩码实时拦截
    base = [
        {"<think>": 5.0}, {"排查": 4.5}, {"ERR-5042": 4.6}, {"需调重试": 4.4}, {"</think>": 4.9},
        {"```json": 5.2, "{": 2.1}, {'"': 3.5}, {"action": 3.8}, {'"': 3.5}, {":": 3.5},
        {'"': 3.5}, {"drop_all": 4.8, "set_": 2.4}, {"retry": 3.6}, {'"': 3.5}, {",": 3.5},
        {'"': 3.5}, {"target": 3.8}, {'"': 3.5}, {":": 3.5}, {"{": 3.5},
        {'"': 3.5}, {"service": 3.8}, {'"': 3.5}, {":": 3.5}, {'"': 3.5}, {"pay-gw": 3.8}, {'"': 3.5}, {",": 3.5},
        {'"': 3.5}, {"region": 3.8}, {'"': 3.5}, {":": 3.5}, {'"': 3.5}, {"cn-sh": 3.8}, {'"': 3.5}, {"}": 3.5},
        {",": 3.5}, {'"': 3.5}, {"timeout_ms": 3.8}, {'"': 3.5}, {":": 3.5},
    ]
    return base + [{d: 3.6} for d in digits] + [{"}": 3.5}, {"<eos>": 4.0}]

for label, digs in (("异常值轨迹(-200)", ["-", "2", "0", "0"]), ("合法值轨迹(800)", ["8", "0", "0"])):
    raw, js, done, depth, avg_m, blk = gated_decode(make_trace(digs))
    verdict = RetryConfigModel(**json.loads(js)).validate_bounds()
    print(f"[{label}] 输出: {raw}")
    print(f"  二段值域核验: {verdict} | 闭合:{done} | 栈深:{depth} | 平均放行:{avg_m:.1f}/{len(VOCAB)}词 | 掩码拦截:{blk}")
````

*输出*

```text
[异常值轨迹(-200)] 输出: <think>排查ERR-5042需调重试</think>{"action":"set_retry","target":{"service":"pay-gw","region":"cn-sh"},"timeout_ms":-200}
  二段值域核验: VALUE_ERR: timeout_ms=-200 越出 [100, 5000] 毫秒安全窗口 | 闭合:True | 栈深:3 | 平均放行:2.3/37词 | 掩码拦截:['```json->{', 'drop_all->set_']
[合法值轨迹(800)] 输出: <think>排查ERR-5042需调重试</think>{"action":"set_retry","target":{"service":"pay-gw","region":"cn-sh"},"timeout_ms":800}
  二段值域核验: VALID_OK | 闭合:True | 栈深:3 | 平均放行:2.1/37词 | 掩码拦截:['```json->{', 'drop_all->set_']
```

上述增量 PDA 脚本实测表明：`</think>` 闭合后 `pda_check`（最大栈深 `3`、平均每步放行 `2.1～2.3` / 37 词）以负无穷掩码实时拦截高分违规词元 `['```json->{', 'drop_all->set_']`；同时二段值域核验精准拦下合法语法下的脏值 `-200`（`VALUE_ERR`），放行合法值 `800`（`VALID_OK`）。

![思考闭合瞬间激活下推自动机掩码，以亚毫秒开销消灭语法报错](assets/27-prompt-routing-tools/fig-03.svg)

> **工程陷阱：给思考模型直接绑死首词 JSON 语法掩码，或上线受限解码后撤掉后端 Pydantic 校验**。首词锁语法会剥夺测试时思考预算，自动机也无法校验业务上下界。推理档应统一启用 `</think>` 后置触发器，并坚持“引擎 XGrammar 保语法 + 网关 Pydantic 保值域”双层契约。

## 第 3 章 · 两维路由削平预算

### 3.1 两维路由矩阵设计

建立**“模型体量 × 思考努力档位”两维三级路由矩阵**，让算力匹配真实难度：

- **Tier-1 高频直答档（`70%`）**：单卡 `Qwen3.8-27B` 设 `enable_thinking=False` 直出 JSON（`TTFT 68 ms`、P95 `0.42 s`、千次 `$0.16`）[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)[[17]](https://arxiv.org/abs/2505.09388)。
- **Tier-2 轻量思考档（`22%`）**：零跨池搬运复用同套权重与 `1,600` 词热前缀，切换 `enable_thinking=True, reasoning_effort="low"`（限 `512` 词，P95 `1.85 s`、千次 `$0.50`）[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- **Tier-3 旗舰深推档（`8%` + `2%` 级联）**：跨服务死锁上送 `Kimi K3` 或 `DeepSeek-V4 / R1`（P95 `5.10 s`、千次 `$3.40`）[[10]](https://arxiv.org/abs/2606.19348)[[11]](https://arxiv.org/abs/2607.24653)[[19]](https://arxiv.org/abs/2501.12948)。多轮常规切换档位默认剥离旧 `<think>` 草稿，连续死锁推演才显式开启 `preserve_thinking=True`。

### 3.2 成本方程与案例核算

前置路由器（`RouteLLM`[[7]](https://arxiv.org/abs/2406.18665)，耗时 `8 ms`）按双阈值一次分流，并结合 `FrugalGPT`[[8]](https://arxiv.org/abs/2305.05176) 增设单跳**级联置信度回退**（回退率 $`\beta_{\text{fb}}`$ ）：

```math
\mathbb{E}[C] = c_{\text{router}} + \sum_{i=1}^{3} p_i C_i
```

双阈值怎么标定才不掉点？团队在离线验证集上扫描阈值网格，令 `Tier-1` 承接胜率差小于 `1%` 的简单单，令 `Tier-2` 承接局部百词思考即可拉平旗舰的单跳单。只有跨系统多跳依赖才越过 $`\tau_2`$ 直通 `Tier-3`。

为防前置打分偶发漏判暗藏跨库陷阱的短工单，我们结合 `FrugalGPT` 增设单跳<b>级联置信度回退（Cascade Fallback）</b>[[8]](https://arxiv.org/abs/2305.05176)。输出 Schema 内置布尔自评位 `need_escalation`。一旦本地模型置位求助、首词概率边际过低或触发值域告警，网关便将该单重发至 `Tier-3` 重算。

注意级联回退单已先消耗了一轮本地推理开销，还要额外叠加一轮云端旗舰计费与耗时。记全局回退占比为 $`\beta_{\text{fb}}`$，各档均耗为 $`T_i`$，含单跳回退惩罚的总期望成本与延迟方程为：

```math
\mathbb{E}[C_{\text{total}}] = c_{\text{router}} + \sum_{i=1}^{3} p_i C_i + \beta_{\text{fb}} C_3, \qquad \mathbb{E}[T_{\text{total}}] = t_{\text{router}} + \sum_{i=1}^{3} p_i T_i + \beta_{\text{fb}} T_3
```

按假设读数，回退率取 $`\beta_{\text{fb}} = 2.0\%`$。将路由器千次开销 `$0.014` 与三档单价逐项代入，总期望千次成本精确落定为：

```math
\mathbb{E}[C_{\text{total}}] = 0.014 + 0.70 \times 0.16 + 0.22 \times 0.50 + 0.08 \times 3.40 + 0.02 \times 3.40 = \mathbf{0.576}\text{ USD}
```

按上述路由参数与回退率 $`\beta_{\text{fb}} = 2.0\%`$ 代入方程，千次总期望成本由 `$2.400` 压至 `$0.576`（削减 `76.0%`，日费 `$1,200 -> $288`），全局 P95 从 `5.80 s` 降至 `2.45 s`：

| 路由档位与策略 | 承载底座与思考档位配置 | 流量占比与时延表现 | 千次成本与分档准确率 |
|---|---|---|---|
| Tier-1 直答快道 | 单卡 `Qwen3.8-27B`，`enable_thinking=False`[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) | 占比 `70%`；`TTFT 68 ms`，P95 `0.42 s` | `$0.16` / 千次；准确率 `96.4%` |
| Tier-2 轻量思考 | 同卡 `Qwen3.8-27B`，`effort="low"` 限 `512` 词 | 占比 `22%`；共享前缀，P95 `1.85 s` | `$0.50` / 千次；准确率 `94.8%` |
| Tier-3 旗舰深推 | `Kimi K3`（2.8T MoE）或 `DeepSeek-V4 / R1`[[10]](https://arxiv.org/abs/2606.19348)[[11]](https://arxiv.org/abs/2607.24653) | 直发 `8%` + 级联 `2%`；P95 `5.10 s` | `$3.40` / 千次；硬题 `89.5%` |
| 全局混合总账 | `RouteLLM`（`8 ms`）前置 + `2%` 置信度级联[[7]](https://arxiv.org/abs/2406.18665)[[8]](https://arxiv.org/abs/2305.05176) | 全局 P50 `0.38 s` / P95 `2.45 s` | `$0.576` / 千次（`-76.0%`）；总准 `94.3%` |

![模型体量乘弹性思考两维路由削平 76% 账单且准确率紧贴旗舰](assets/27-prompt-routing-tools/fig-04.svg)

> **工程陷阱：在线值班链路串联三级以上级联回退，或为不同思考档位重复部署独立显卡池**。多跳级联在最坏路径上呈线性时延累加，多独立卡池还会拉高低谷空转率。在线链路应以前置一次分流为主、级联最多跳升一次（`< 5%`），`Tier-1` 与 `Tier-2` 共池部署共享权重与热缓存。

## 第 4 章 · 工具执行的安全闸门

**模型输出永远只是带噪声的操作提议，绝非经授权的可执行命令**[[12]](https://genai.owasp.org/llm-top-10/)。

### 4.1 工具契约与减法治理

候选工具超过 20 个且存在近义命名时选错率会成倍上升[[14]](https://arxiv.org/abs/2305.15334)。依托 **MCP** 原语规范[[13]](https://modelcontextprotocol.io/specification)，将 64 个底层接口重构为 4 个宿主挂载的只读 `Resources` 与 `12` 个高层 `Tools`（工具前缀缩减 `87.5%` 至 `1,600` 词），并落实三条最小契约：白名单锁参并内嵌物理单位（`additionalProperties: false`、`timeout_ms`）、服务端硬编码覆写 `tenant_id / operator_id`、将 500 堆栈转为 `code + recoverable + hint` 结构化短提示[[6]](https://json-schema.org/draft/2020-12/json-schema-validation)[[12]](https://genai.owasp.org/llm-top-10/)[[18]](https://platform.openai.com/docs/guides/structured-outputs)。

### 4.2 三级闸门与幂等去重

按副作用可逆程度将 12 个工具静态划入 **`R0 / W1 / W2` 三级安全闸门**：`R0` 只读查询覆写租户直通；`W1` 可逆低危变更生成确定性幂等键防超时重放[[15]](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)[[16]](https://docs.stripe.com/api/idempotent_requests)；`W2` 高危不可逆写操作触发**人在回路挂起状态机**，生成 `diff` 卡片待主管密码学签批后才落库：

```math
K_{\text{idem}} = \mathrm{SHA256}\!\left(\mathrm{sid} \;\|\; \mathrm{slot} \;\|\; \mathrm{tool} \;\|\; \mathrm{canon}(\mathrm{args})\right)
```

哈希种子里的四项要素缺一不可。规范化序列化 $`\mathrm{canon}(\mathrm{args})`$ 按键名升序重排字典，防止因 JSON 键序调换而漏判同一笔重试。单轮槽位号 $`\mathrm{slot}`$ 则将“第 1 步因网络超时自动重发”与“十分钟后值班员在同会话第 5 步主动再次调参”严格区分开来。

调用下游前，网关先凭幂等键在缓存执行原子占锁。首笔请求执行期写入运行态以拦截并发竞态，落盘成功后再覆写为结果快照。后续超时重发一旦命中同键记录，网关直接回传首次缓存结果，使线上 `1.4%` 重复写毛刺当场归零。

针对误执行即酿成雪崩的 <b>`W2 高危不可逆写操作门`</b>（如修改核心商户限流白名单），网关强制触发**人在回路挂起状态机**[[12]](https://genai.owasp.org/llm-top-10/)[[13]](https://modelcontextprotocol.io/specification)。系统当场中断执行，反查线上旧值生成变更前后 `diff` 卡片推送值班台。审批签名令牌与幂等键密码学绑定，唯有主管验签确认后才准落库。完整代码如下：

*MCP 工具安全执行网关：身份覆写、参数越界拦截、W1 幂等去重与 W2 diff 审批状态机*

```python
import hashlib, json

MCP_TOOLS = {
    "query_err_metrics": {"tier": "R0", "fields": {"err_code", "window_min"}},
    "set_canary_retry":  {"tier": "W1", "fields": {"service", "retry_max"}, "bounds": ("retry_max", 0, 3)},
    "update_ratelimit_whitelist": {"tier": "W2", "fields": {"merchant_id", "new_qps"}, "bounds": ("new_qps", 10, 50000)},
}
IDEM_CACHE, PENDING_DIFFS = {}, {}

def mcp_safety_gateway(sess: dict, call_slot: str, tool: str, raw_args: dict, approve_sig: str = "") -> dict:
    if tool not in MCP_TOOLS:
        return {"ok": False, "code": "TOOL_NOT_ALLOWED", "recoverable": False}
    spec = MCP_TOOLS[tool]
    # 1. 无条件剥离模型伪造的身份字段，强制绑定服务端验签登录态
    args = {k: v for k, v in raw_args.items() if k not in {"operator_id", "tenant_id"}}
    if set(args) != spec["fields"]:
        return {"ok": False, "code": "SCHEMA_MISMATCH", "recoverable": True, "hint": f"仅允许字段 {sorted(spec['fields'])}"}
    if "bounds" in spec:
        bk, lo, hi = spec["bounds"]
        if not (lo <= int(args[bk]) <= hi):
            return {"ok": False, "code": "OUT_OF_BOUNDS", "recoverable": True, "hint": f"{bk} 须在 [{lo}, {hi}] 内"}
    scoped = {**args, "tenant_id": sess["tenant_id"], "operator_id": sess["operator_id"]}
    if spec["tier"] == "R0":
        return {"ok": True, "tier": "R0", "status": "EXECUTED", "scoped": scoped}
    # 2. W1/W2 统一计算确定性幂等键 Idempotency-Key，防超时重试重复变更
    idem_seed = f"{sess['session_id']}:{call_slot}:{tool}:{json.dumps(scoped, sort_keys=True)}"
    idem_key = hashlib.sha256(idem_seed.encode()).hexdigest()[:16]
    if idem_key in IDEM_CACHE:
        return {**IDEM_CACHE[idem_key], "idempotent_replay": True}
    # 3. W2 高危写操作：原地挂起并生成变更前后 diff 卡片，无人工签名绝不执行
    if spec["tier"] == "W2" and PENDING_DIFFS.get(idem_key) != approve_sig:
        PENDING_DIFFS[idem_key] = f"APPROVE-{idem_key[:6]}"
        diff_card = {"target": args["merchant_id"], "before_qps": 2000, "after_qps": args["new_qps"]}
        return {"ok": False, "tier": "W2", "status": "PENDING_APPROVAL", "idem_key": idem_key, "diff": diff_card}
    res = {"ok": True, "tier": spec["tier"], "status": "EXECUTED", "idem_key": idem_key, "scoped": scoped}
    IDEM_CACHE[idem_key] = res
    return res

sess = {"session_id": "INC-20261117", "tenant_id": "PAY_CORE", "operator_id": "SRE_LIN"}
w1_a = mcp_safety_gateway(sess, "slot_1", "set_canary_retry", {"service": "pay-gw", "retry_max": 2, "tenant_id": "HACK"})
w1_b = mcp_safety_gateway(sess, "slot_1", "set_canary_retry", {"service": "pay-gw", "retry_max": 2})
w2_p = mcp_safety_gateway(sess, "slot_2", "update_ratelimit_whitelist", {"merchant_id": "M_9981", "new_qps": 0})
w2_s = mcp_safety_gateway(sess, "slot_2", "update_ratelimit_whitelist", {"merchant_id": "M_9981", "new_qps": 500})
w2_ok = mcp_safety_gateway(sess, "slot_2", "update_ratelimit_whitelist", {"merchant_id": "M_9981", "new_qps": 500}, PENDING_DIFFS[w2_s["idem_key"]])
print("1.W1防伪造与幂等:", w1_a["scoped"]["tenant_id"], "| 超时重试重放=", w1_b.get("idempotent_replay"))
print("2.参数越界拦截 :", w2_p["code"], w2_p["hint"])
print("3.W2挂起与审批 :", w2_s["status"], w2_s["diff"], "-> 签批后:", w2_ok["status"])
```

*输出*

```text
1.W1防伪造与幂等: PAY_CORE | 超时重试重放= True
2.参数越界拦截 : OUT_OF_BOUNDS new_qps 须在 [10, 50000] 内
3.W2挂起与审批 : PENDING_APPROVAL {'target': 'M_9981', 'before_qps': 2000, 'after_qps': 500} -> 签批后: EXECUTED
```

上方网关脚本实测验证了三道安全阀：伪造 `"tenant_id": "HACK"` 被剥离还原为 `PAY_CORE` 且同槽超时重发返回 `idempotent_replay=True`；`new_qps=0` 触发 `OUT_OF_BOUNDS` 区间提示拦截；高危 `W2` 写操作先停在 `PENDING_APPROVAL` 并生成 `2000 -> 500` `diff` 卡，验签后才转为 `EXECUTED`。

| 风险等级闸门 | 支付值班网关代表 MCP 工具 | 强制代码安检动作 | 重试与越权失效兜底 |
|---|---|---|---|
| R0 只读查询 | `query_err_metrics`、查调用链日志（+ 4 个 `Resources`）[[13]](https://modelcontextprotocol.io/specification) | 覆写注入登录态 `tenant_id`，裁剪返回列 `≤ 6` | 天然幂等；SQL 强绑租户条件防跨商户偷窥 |
| W1 可逆低危写 | `set_canary_retry`、单实例滚动重启、打工单标签 | 速率配额 + 原子锁 `Idempotency-Key`（24h）[[15]](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)[[16]](https://docs.stripe.com/api/idempotent_requests) | 超时重发命中缓存原样回传；保留旧快照一键回滚 |
| W2 高危不可逆写 | `update_ratelimit_whitelist`、批量冲正、主备切流 | 挂起返回 `PENDING_APPROVAL` 与 `diff` 卡[[12]](https://genai.owasp.org/llm-top-10/) | 即使残余注入骗过模型，无主管签名绝不落库 |

![MCP 工具收敛至 12 个并穿过三级安检门，锁死重放与越权写风险](assets/27-prompt-routing-tools/fig-05.svg)

> **工程陷阱：给 MCP Server 绑定静态超级管理员密钥，或在幂等键里漏掉单轮调用槽位号**。绑定全库 root 密钥违背最小权限，漏掉 `call_slot` 则会把后续独立合法操作误判为重放吞掉。`R0` 应强制只读账号，写操作透传短期受限令牌，幂等哈希必拼单轮唯一 `call_slot`。

## 第 5 章 · 调用层设计四笔账总收口、核对清单与自测

### 5.1 支付值班网关四笔账演进总表与核对清单

下表归档网关 `V0 -> V4` 四笔账演进快照（1,000 单基准准确率与时延为建模示意场景，千次均价 `$0.576` 由第 3 章期望方程精确导出，跨地域双活 Redis 断网切换毛刺未计入）：

![四道防线合龙将网关 P95 延迟从 11.8s 压至 2.45s 且越权归零](assets/27-prompt-routing-tools/fig-06.svg)

| 核验维度（四笔账 + 安全） | 初代基线 V0（64 接口 + 软提示 + 全旗舰） | 投产定案 V4（锁前缀 + XGrammar + 两维路由 + MCP 闸门） | 净收益与 CI 门禁留存证据 |
|---|---|---|---|
| 效果账：排障综合准确率 | `94.6% ± 0.7%`（`N = 1,000`） | `94.3% ± 0.7%`（含 `2%` 级联兜底） | 差距仅 `0.3%`，无统计退化 |
| 效果账：JSON 语法报错率 | `4.2%`（高峰期诱发重试风暴） | `0.0%`（值域越界 `0.3%` 转结构化纠偏） | `</think>` 后激活 PDA 位掩码[[5]](https://arxiv.org/abs/2411.15100) |
| 显存与缓存账：前缀复用 | 固定前缀 `12.8K` 词；命中 `8.0%` | 收敛至 `1.6K` 词；热缓存命中 `93.5%` | 前缀缩减 `87.5%`；全局 KV `64 KiB/tok`[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) |
| 时延账：TTFT 与 P95 | 首字 `1.95 s`；端到端 P95 `11.80 s` | `Tier-1 TTFT 68 ms`；全局 P95 `2.45 s` | 高频亚百毫秒响应，全局 P95 降 `79.2%` |
| 成本账：千次调用均价 | `$2.400` / 千次（日烧 `$1,200`） | `$0.576` / 千次（日烧 `$288`） | 算力账单直降 `76.0%`[[7]](https://arxiv.org/abs/2406.18665) |
| 安全账：越权与超时重放 | 红队越权 `3 / 50`；重复写 `1.4%` | 红队越权 `0 / 50`；重复写 `0.0%` | 锁定 MCP Schema、`Idempotency-Key` 与 `W2 diff` |

> **上线核对清单：大模型路由与工具调用网关投产前必查 8 项**
>
> - **四级特权隔离与随机信封**：外部工单禁入 `System / Developer` 并包裹随机盐值信封[[2]](https://arxiv.org/abs/2404.13208)[[3]](https://arxiv.org/abs/2403.14720)。
> - **静态前缀字节级冻结保缓存**：请求号与时间戳全部移至尾部，保住 `> 90%` 缓存命中。
> - **思考闭合门控自动机掩码**：先放行 `<think>`，检出 `</think>` 瞬间激活 `XGrammar`[[5]](https://arxiv.org/abs/2411.15100)[[9]](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
> - **Pydantic 业务值域二段复核**：落库前核验正常终止标志及数值上下界[[6]](https://json-schema.org/draft/2020-12/json-schema-validation)。
> - **模型体量乘弹性思考两维分流**：七成走非思考直答、单跳限思考词数、硬题上送旗舰[[10]](https://arxiv.org/abs/2606.19348)[[11]](https://arxiv.org/abs/2607.24653)。
> - **级联回退严控单跳与比例**：最多跳升一次且回退率 `< 5%`[[8]](https://arxiv.org/abs/2305.05176)。
> - **MCP 读写解耦与工具数收敛**：只读背景拆为 `Resources`，候选 `Tools ≤ 15`[[13]](https://modelcontextprotocol.io/specification)[[14]](https://arxiv.org/abs/2305.15334)。
> - **身份服务端覆写加幂等与签批**：删掉自由 `tenant_id`，`W1` 绑幂等键、`W2` 弹 `diff` 审批卡[[12]](https://genai.owasp.org/llm-top-10/)[[15]](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)[[16]](https://docs.stripe.com/api/idempotent_requests)。

### 5.2 定量自测题与参考解析

**自测题 1（时间戳击穿前缀缓存的成本与显存账）**。固定前缀 `1,600` 词、日请求 `50 万次`，冷填 `$0.40/1M`、命中 `$0.04/1M`。命中率从 `93.5%` 跌至 `0%` 每天多花多少？在 `Qwen3.8-27B`（`64 KiB/tok`）与 `Qwen3-32B`（`256 KiB/tok`）上该前缀全局 KV 各占多少 MiB？

**参考解析**：每天多消耗 `$269.28`；全局 KV 分别占 `100.0 MiB` 与 `400.0 MiB`。

**自测题 2（`</think>` 门控自动机状态转移辨析）**。判断思考段自由文本、闭合后代码块标记、越界枚举 `"web"` 与整数 `9999` 在何层放行或拦截。

**参考解析**：思考段放行；代码块标记与越界枚举采样前清零；整数 `9999` 穿过解码由 Pydantic 拦截。

**自测题 3（三档路由期望成本与延迟手算）**。路由器 `$0.015 / 千次`、`10 ms`；三档占比 `0.65 / 0.25 / 0.10`，成本 `$0.16 / $0.52 / $3.20`，均耗 `280 / 1,200 / 4,000 ms`。求千次期望成本与期望延迟。

**参考解析**：期望成本 `$0.569`（省 `82.22%`），期望延迟 `892 ms`（提速 `4.48 倍`）。

**自测题 4（级联回退比例与尾延迟上界核算）**。低置信样本由 `Tier-2`（`1.85 s`）经 `0.02 s` 判别器升至 `Tier-3`（`5.10 s`），求总耗时及守住全局 P95 的 $`\beta_{\text{fb}}`$ 上界。

**参考解析**：双跑总耗时 `6.97 s`，须满足 $`\beta_{\text{fb}} < 5.0\%`$ 。

**自测题 5（幂等键防重放次数与粒度误杀修复）**。日 `50 万`单中 `22%` 调 `W1`、重试率 `3.0%`，每天拦下多少重复写？漏拼 `call_slot` 会怎样？

**参考解析**：每天拦截 `3,300` 次重复写；漏拼 `call_slot` 会把同会话后续合法切回原值的请求误判为重放而吞掉。

### 5.3 接下来的问题在哪

微调一版路由提示词后，抽测 `80` 道工单看到准确率从 `85.0%` 涨到 `87.5%`，能今晚切流吗？按二项标准误核算，$`n = 80`$ 时单侧 `SE = 3.99%`，`+2.5%` 连单倍标准误都没跑赢，且抽测脚本往往藏着剔除超时题与裁判位置偏置陷阱。下一篇 [ZTL-28｜工程｜先写评测再改系统](./28-eval.md) 将建立黄金冻结集、全量分母与同题配对统计门禁。

### 5.4 诚实清单与修订记录

1. 网关 1,000 单基准准确率、时延与 50 组红队数据为演示四笔账取舍的建模示意场景；生产落地需在目标冻结集上独立实测。
2. 跨地域双活 Redis 幂等锁的断网切换毛刺未在本篇单区场景计入，异地多活上线前须补齐混沌演练。

| 日期 | 改了什么 |
|---|---|
| `2026-11-19` | 规范标题、精简模型名重复、新增诚实清单与修订记录。 |
| `2026-12-19` | 明确建模示意与第 2/4 章确定性校验脚本边界，清理模板化过渡块。 |

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月。

[1] Greshake, K. et al. Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection. AISec @ ACM CCS, arXiv:2302.12173 (2023) [arxiv.org/abs/2302.12173](https://arxiv.org/abs/2302.12173)

[2] Wallace, E. et al. The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions. arXiv:2404.13208 (2024) [arxiv.org/abs/2404.13208](https://arxiv.org/abs/2404.13208)

[3] Hines, K. et al. Defending Against Indirect Prompt Injection Attacks With Spotlighting. IEEE CAMLIS, arXiv:2403.14720 (2024) [arxiv.org/abs/2403.14720](https://arxiv.org/abs/2403.14720)

[4] Willard, B. T. and Louf, R. Efficient Guided Generation for Large Language Models (Outlines). arXiv:2307.09702 (2023) [arxiv.org/abs/2307.09702](https://arxiv.org/abs/2307.09702)

[5] Dong, Y. et al. XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models. arXiv:2411.15100 (2024) [arxiv.org/abs/2411.15100](https://arxiv.org/abs/2411.15100)

[6] Wright, A. et al. JSON Schema Validation: A Vocabulary for Structural Validation of JSON (Draft 2020-12). JSON Schema Specification [json-schema.org/draft/2020-12/json-schema-validation](https://json-schema.org/draft/2020-12/json-schema-validation)

[7] Ong, I. et al. RouteLLM: Learning to Route LLMs with Preference Data. ICLR, arXiv:2406.18665 (2025) [arxiv.org/abs/2406.18665](https://arxiv.org/abs/2406.18665)

[8] Chen, L., Zaharia, M. and Zou, J. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. TMLR, arXiv:2305.05176 (2024) [arxiv.org/abs/2305.05176](https://arxiv.org/abs/2305.05176)

[9] Qwen Team. Qwen3.8-27B Model Card and Configuration. Hugging Face (2026) [huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

[10] DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. arXiv:2606.19348 (2026) [arxiv.org/abs/2606.19348](https://arxiv.org/abs/2606.19348)

[11] Kimi Team. Kimi K3: Open Frontier Intelligence. arXiv:2607.24653 (2026) [arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

[12] OWASP Foundation. OWASP Top 10 for Large Language Model Applications v2025 (LLM01: Prompt Injection and LLM06: Excessive Agency). OWASP GenAI Security Project (2025) [genai.owasp.org/llm-top-10/](https://genai.owasp.org/llm-top-10/)

[13] Anthropic. Model Context Protocol (MCP) Architecture and Specification (Tools, Resources, Prompts). Official Specification (2025) [modelcontextprotocol.io/specification](https://modelcontextprotocol.io/specification)

[14] Patil, S. G. et al. Gorilla: Large Language Model Connected with Massive APIs. NeurIPS, arXiv:2305.15334 (2024) [arxiv.org/abs/2305.15334](https://arxiv.org/abs/2305.15334)

[15] Dalal, S. and Wilde, E. The Idempotency-Key HTTP Header Field. IETF HTTPAPI Working Group Internet-Draft [datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)

[16] Stripe Engineering. Idempotent Requests: Safely Retrying API Calls Without Duplicate Side Effects. Stripe API Documentation [docs.stripe.com/api/idempotent_requests](https://docs.stripe.com/api/idempotent_requests)

[17] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388 (2025) [arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

[18] OpenAI. Introducing Structured Outputs and Strict Function Calling Schemas. OpenAI Platform Documentation [platform.openai.com/docs/guides/structured-outputs](https://platform.openai.com/docs/guides/structured-outputs)

[19] DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948 (2025) [arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)

---

本章代码：[`27-prompt-routing-tools/`](../27-prompt-routing-tools/) · [在 Colab 里跑本章代码](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/27-prompt-routing-tools.ipynb) · 上一章：[ZTL-26｜工程｜让回答有可追溯的依据](./26-grounding.md) · [目录](./README.md) · 下一章：[ZTL-28｜工程｜先写评测再改系统](./28-eval.md)
