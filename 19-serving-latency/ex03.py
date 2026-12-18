# ZTL-19｜系统｜判断慢在哪，以及请求怎样排队 · 分块混批 + 异步重叠离散事件模拟器与单卡 H100 案例模型线上排障三阶段对账脚本
import random

POOL_MIB, GDN_SLOT_MIB, GPU_USD_H = 26_240.0, 144.0, 3.00

def sim_step_scheduler(chunk_budget=None, async_overlap=False):
    decodes = [16] * 12                       # 12 路在线流式 Decode，各剩 16 词待吐
    prefill_rem, arrived = 0, False
    t_ms, last_emit, max_itl = 0.0, [0.0] * 12, 0.0
    cpu_bubble = 0.0 if async_overlap else 2.4
    while any(d > 0 for d in decodes) or prefill_rem > 0 or not arrived:
        if not arrived and t_ms >= 36.0:
            prefill_rem, arrived = 32768, True   # t=36ms 突入一条 32K 仓库审阅请求
        act_d = [i for i, d in enumerate(decodes) if d > 0]
        if chunk_budget is None and prefill_rem > 0:
            p_tok, d_run = prefill_rem, []       # 旧式 Prefill-First: 整块独占挂起全部解码
        else:
            d_run = act_d
            raw_b = max(0, (chunk_budget or 0) - len(d_run))
            p_tok = min(prefill_rem, (raw_b // 64) * 64 or raw_b)  # 对齐 64 词 GDN 块边界
        if p_tok > 0 and not d_run:
            gpu_ms = 0.0146 * p_tok
        elif p_tok > 0 and d_run:
            gpu_ms = max(16.2, 0.0098 * p_tok + 1.1)
        else:
            gpu_ms = 16.2 + 0.14 * len(d_run)
        t_ms += gpu_ms + cpu_bubble
        prefill_rem -= p_tok
        for i in d_run:
            if i < 12:
                max_itl = max(max_itl, t_ms - last_emit[i])
            last_emit[i] = t_ms
            decodes[i] -= 1
        if arrived and prefill_rem == 0 and len(decodes) == 12:
            decodes.append(6)
            last_emit.append(t_ms)
    return round(t_ms, 1), round(max_itl, 1)

def sim_serving_stage(chunk_budget, async_overlap, unified, kv_kib, aligned_ckpt=False, seed=42, horizon_ms=60_000.0):
    rng = random.Random(seed)
    # 60s 混合压测流 (9.0 req/s: 85% 多轮代码对话 + 15% 带 24K 公共规则头的 32K 审阅单)
    arrivals, t = [], 0.0
    while t < horizon_ms:
        t += rng.expovariate(9.0 / 1000.0)
        is_long = rng.random() < 0.15
        kv_len = (8192 if aligned_ckpt else 32768) if is_long else rng.randint(4096, 8192)
        p_rem = (8192 if aligned_ckpt else 32768) if is_long else rng.randint(1024, 2048)
        arrivals.append({"t_arr": t, "kv_len": kv_len, "p_rem": p_rem, "o_len": rng.randint(220, 290),
                         "emitted": 0, "t_first": None, "last": None})

    def mem_ok(reqs, margin=1.0):
        st = len(reqs) * GDN_SLOT_MIB
        kv = sum((r["kv_len"] + r["emitted"]) * kv_kib / 1024.0 for r in reqs)
        if unified:
            return (st + kv) <= POOL_MIB * margin
        return st <= POOL_MIB * 0.22 * margin and kv <= POOL_MIB * 0.78 * margin

    t_ms, idx, wait, active = 0.0, 0, [], []
    itls, tpots, good_toks, preempts = [], [], 0, 0
    cpu_bubble = 0.0 if async_overlap else 2.4
    admit_margin = 0.85 if unified else 1.00  # 统一池留 15% 水位防增长溢出；死池吃满直至抢占

    while t_ms < horizon_ms:
        while idx < len(arrivals) and arrivals[idx]["t_arr"] <= t_ms:
            wait.append(arrivals[idx]); idx += 1
        wait = [r for r in wait if r["emitted"] > 0 or (t_ms - r["t_arr"]) < 2500.0]
        while wait and mem_ok(active + [wait[0]], admit_margin):
            active.append(wait.pop(0))
        if not active:
            t_ms = arrivals[idx]["t_arr"] if idx < len(arrivals) else horizon_ms
            continue

        # 显存随解码增长溢出：驱逐最晚在途解码单回等待队尾，等待空槽并全量重算上下文
        while active and not mem_ok(active, 1.0):
            dec_idx = next((j for j in range(len(active) - 1, -1, -1) if active[j]["emitted"] > 0), len(active) - 1)
            vic = active.pop(dec_idx)
            vic["p_rem"] = vic["kv_len"] + vic["emitted"]
            wait.append(vic); preempts += 1

        prefilling = [r for r in active if r["p_rem"] > 0]
        decoding = [r for r in active if r["p_rem"] == 0]
        if chunk_budget is None and prefilling:
            p_tok, d_run = prefilling[0]["p_rem"], []
            prefilling[0]["p_rem"] = 0
        else:
            d_run = decoding
            raw_b = max(0, (chunk_budget or 0) - len(d_run))
            budget = (raw_b // 64) * 64 or raw_b
            p_tok = 0
            for r in prefilling:
                take = min(r["p_rem"], budget - p_tok)
                r["p_rem"] -= take; p_tok += take
                if p_tok >= budget:
                    break

        gpu_ms = (0.0146 * p_tok if (p_tok > 0 and not d_run) else
                  max(16.2 + 0.08 * len(d_run), 0.0098 * p_tok + 1.1) if p_tok > 0 else
                  16.2 + 0.11 * len(d_run))
        t_ms += gpu_ms + cpu_bubble

        done = []
        for r in d_run:
            if r["t_first"] is None:
                r["t_first"] = t_ms
            else:
                itls.append(t_ms - r["last"])
            r["last"] = t_ms; r["emitted"] += 1
            if r["emitted"] >= r["o_len"]:
                done.append(r)
        for r in done:
            active.remove(r)
            ttft, tpot = r["t_first"] - r["t_arr"], (t_ms - r["t_first"]) / max(r["o_len"] - 1, 1)
            tpots.append(tpot)
            if ttft <= 2500.0 and tpot <= 35.0:
                good_toks += r["o_len"]

    pct = lambda arr, q: sorted(arr)[int(q * (len(arr) - 1))] if arr else 0.0
    good_tps = good_toks / (horizon_ms / 1000.0)
    usd_m = GPU_USD_H / (good_tps * 3600.0 / 1e6) if good_tps > 0 else 99.99
    return preempts, pct(itls, 0.99), pct(tpots, 0.99), good_tps, usd_m

for tag, cb, ov in [("故障基线: Prefill-First + 同步排批", None, False),
                    ("仅开分块: Chunked 2048 + 同步排批",  2048, False),
                    ("分块+重叠: Chunked 2048 + 异步重叠", 2048, True)]:
    tot, itl = sim_step_scheduler(cb, ov)
    print(f"{tag:32s} | 批次完工:{tot:6.1f}ms | 老用户 max_ITL:{itl:5.1f}ms")

STAGE_CFGS = [
    ("故障态: 整块Prefill+预划死池+BF16",        None, False, False, 64, False),
    ("阶段一: 仅开2048分块+异步重叠(仍满池抢占)", 2048,  True, False, 64, False),
    ("投产态: 分块重叠+统一双向池+FP8+对齐检查点", 2048,  True,  True, 32,  True),
]
for name, cb, ov, uni, kv, ck in STAGE_CFGS:
    pre, p99_itl, p99_tpot, good_tps, usd_m = sim_serving_stage(cb, ov, uni, kv, ck)
    print(f"{name:38s} | 抢占:{pre:2d}/分 | P99_ITL:{p99_itl:5.1f}ms | "
          f"P99_TPOT:{p99_tpot:5.1f}ms | Goodput:{good_tps:4.0f} tok/s | ${usd_m:.2f}/M")
