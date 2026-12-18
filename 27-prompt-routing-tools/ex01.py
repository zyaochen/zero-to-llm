# ZTL-27｜工程｜提示、路由与工具边界 · 思考闭合门控（</think> Gated）JSON 状态机词表掩码解码与业务值域二段校验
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
