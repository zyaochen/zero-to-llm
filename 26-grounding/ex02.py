# ZTL-26｜工程｜让回答有可追溯的依据 · 两阶段引文与原子断言忠实度核验器：确定性锚点校验 + NLI 蕴含门禁与原文回退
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
