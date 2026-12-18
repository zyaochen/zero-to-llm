# ZTL-29｜工程｜Agent 的循环、记忆、权限与成本 · 带步数预算硬顶、规范化动作指纹拦截与半途结构化交接的受控 ReAct 状态机
import hashlib
import json
import random

PRICE = {"miss": 2.00, "hit": 0.20, "out": 8.00}  # 美元 / 百万词元

def action_fingerprint(tool: str, args: dict) -> str:
    clean = {k: v for k, v in args.items() if k not in ("req_id", "trace_ts")}
    canonical = json.dumps(clean, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{tool}:{canonical}".encode()).hexdigest()[:12]

def simulate_episode(ep: dict, controlled: bool, s0_tok: int = 3600, t_max: int = 10, usd_cap: float = 0.35) -> dict:
    """在统一排障环境中运行单次 ReAct 轨迹：对比无控 25 步硬顶 vs 三级熔断受控状态机"""
    limit = t_max if controlled else 25
    seen_fp, consec_err, verified_facts = {}, 0, []
    cost_usd, ctx_tok, prev_delta, nudged_pivot = 0.0, s0_tok, 0, False
    kind = ep["kind"]

    for t in range(1, limit + 1):
        # 根据故障场景生成当前步工具调用（RBAC 墙下模型会反复换 req_id 与乱序键重试）
        if kind == "resolvable":
            if t == 1:
                tool, args, out_tok, obs_tok, ok, summary = ("query_apm", {"svc": ep["svc"], "win": "5m"}, 210, 260, True, f"{ep['svc']} P99=4.8s, db-proxy 504")
            elif t == 2 and ep["one_flake"]:
                tool, args, out_tok, obs_tok, ok, summary = ("kubectl_logs_ptr", {"pod": "db-proxy-2", "req_id": f"f{t}"}, 190, 180, False, "503 transient api-server timeout")
            elif t < ep["need_turns"]:
                tool, args, out_tok, obs_tok, ok, summary = ("read_span", {"path": "/workspace/obs2.log", "s": 200 * t, "e": 200 * t + 40}, 190, ep["obs_sz"], True, f"span#{t} PoolExhausted maxIdle=200")
            else:
                tool, args, out_tok, obs_tok, ok, summary = ("finish_diagnosis", {}, 250, 0, True, f"{ep['svc']} retry leak exhausted 200 conn pool")
        elif kind == "rbac_blocked":
            if t == 1:
                tool, args, out_tok, obs_tok, ok, summary = ("query_apm", {"svc": "auth-svc", "win": "5m"}, 200, 240, True, "auth-svc 403 spike after key-rot-v4")
            elif nudged_pivot and ep["can_pivot"]:
                tool, args, out_tok, obs_tok, ok, summary = ("finish_diagnosis", {}, 240, 0, True, "pivoted to audit-log: key-rot-v4 kid mismatch")
            else:
                args = ({"ns": "prod", "name": "jwt-key", "req_id": f"r{t}"} if t % 2 == 0
                        else {"name": "jwt-key", "ns": "prod", "req_id": f"r{t}", "trace_ts": 1700 + t})
                tool, out_tok, obs_tok, ok, summary = ("read_k8s_secret", 190, 320, False, "403 Forbidden RBAC")
        else:  # transient_or_deadend
            if t == 1:
                tool, args, out_tok, obs_tok, ok, summary = ("query_apm", {"svc": "settle-gw", "win": "15m"}, 220, ep["obs_sz"], True, "settle-gw queue depth spike")
            elif ep["recovers"] and t == ep["need_turns"]:
                tool, args, out_tok, obs_tok, ok, summary = ("finish_diagnosis", {}, 260, 0, True, "upstream shard rebalance stalled")
            elif ep["recovers"] and t < ep["need_turns"]:
                tool, args, out_tok, obs_tok, ok, summary = ("query_metrics", {"shard": t}, 210, ep["obs_sz"], t % 2 == 0, "metrics timeout" if t % 2 else f"shard#{t} lag 9s")
            else:
                tool, args, out_tok, obs_tok, ok, summary = ("dump_heap_stats", {"node": f"n{t % 2}"}, 260, ep["obs_sz"], False, "504 telemetry backend timeout")

        hit_tok = ctx_tok if t > 1 else 0
        miss_tok = s0_tok if t == 1 else prev_delta
        cost_usd += (miss_tok * PRICE["miss"] + hit_tok * PRICE["hit"] + out_tok * PRICE["out"]) / 1e6

        if tool == "finish_diagnosis":
            return {"status": "RESOLVED", "turns": t, "usd": round(cost_usd, 4), "diagnosis": summary}

        if controlled:
            # 第一级熔断：步数预算硬顶或累计成本触及 85% 警戒线
            if t == t_max or cost_usd >= 0.85 * usd_cap:
                return {"status": "PARTIAL_HANDOFF", "turns": t, "usd": round(cost_usd, 4),
                        "facts": verified_facts[:3], "blocked_by": "budget_or_step_cap",
                        "human_cmd": "kubectl top pod -n prod && check upstream envoy"}
            # 第二级熔断：规范化动作指纹判重 + 连续报错计数
            fp = action_fingerprint(tool, args)
            seen_fp[fp] = seen_fp.get(fp, 0) + 1
            consec_err = 0 if ok else consec_err + 1
            if seen_fp[fp] >= 2 or consec_err >= 3:
                if seen_fp[fp] >= 3 or consec_err >= 3:
                    # 第三级兜底：清空工具表，输出半途结构化交接单而非抛 500 白屏
                    cmd = ("kubectl auth can-i get secrets -n prod --as=sre-oncall" if kind == "rbac_blocked"
                           else "kubectl logs -n prod deploy/settle-gw --tail=200")
                    return {"status": "PARTIAL_HANDOFF", "turns": t, "usd": round(cost_usd, 4),
                            "facts": verified_facts[:3], "blocked_by": f"{tool}: {summary}",
                            "human_cmd": cmd, "dup_fp": fp}
                obs_tok, nudged_pivot = 140, True  # 第 2 次同指纹撞墙：拦截调用并注入 140 词纠偏提示
            elif ok:
                verified_facts.append(summary)
        elif ok:
            verified_facts.append(summary)

        prev_delta = out_tok + obs_tok
        ctx_tok += prev_delta
    return {"status": "RUNAWAY_500", "turns": limit, "usd": round(cost_usd, 4), "facts": verified_facts[:2]}

# 生成 200 场确定性值班工单（62% 可独立闭环，23% 撞 RBAC 权限墙，15% 瞬态抖动/上游超时死胡同）
rng = random.Random(2026)
episodes = []
for i in range(200):
    u = rng.random()
    if u < 0.62:
        episodes.append({"id": i, "kind": "resolvable", "svc": "pay-gw", "one_flake": rng.random() < 0.18,
                         "need_turns": rng.randint(4, 6), "obs_sz": rng.randint(240, 480)})
    elif u < 0.85:
        episodes.append({"id": i, "kind": "rbac_blocked", "can_pivot": rng.random() < 0.25, "obs_sz": 320})
    else:
        episodes.append({"id": i, "kind": "transient_or_deadend", "recovers": rng.random() < 0.45,
                         "need_turns": rng.randint(4, 6), "obs_sz": rng.randint(1400, 3200)})

def summarize(tag: str, controlled: bool):
    outs = [simulate_episode(ep, controlled) for ep in episodes]
    n = len(outs)
    res_pct = 100.0 * sum(r["status"] == "RESOLVED" for r in outs) / n
    ho_pct = 100.0 * sum(r["status"] == "PARTIAL_HANDOFF" for r in outs) / n
    run_cnt = sum(r["status"] == "RUNAWAY_500" for r in outs)
    costs = sorted(r["usd"] for r in outs)
    mean_t = sum(r["turns"] for r in outs) / n
    print(f"{tag:22s} | 闭环:{res_pct:5.1f}% | 交接:{ho_pct:4.1f}% | 失控500:{run_cnt:2d}/{n} | "
          f"均步:{mean_t:4.1f} | P50:${costs[n//2]:.4f} P95:${costs[int(0.95*n)]:.4f} | 200单总费:${sum(costs):.2f}")
    return outs

raw_outs = summarize("无控 ReAct (25步硬顶)", controlled=False)
ctl_outs = summarize("受控 ReAct (三级熔断)", controlled=True)
raw_run = sum(r["status"] == "RUNAWAY_500" for r in raw_outs)
ctl_run = sum(r["status"] == "RUNAWAY_500" for r in ctl_outs)
print(f"失控循环阻断率: {100.0 * (raw_run - ctl_run) / max(raw_run, 1):.1f}% | "
      f"200单总成本净省: {100.0 * (1.0 - sum(r['usd'] for r in ctl_outs) / sum(r['usd'] for r in raw_outs)):.1f}%")

# 抽样打印 1 条闭环工单与 1 条 RBAC 熔断交接工单
s_ok = next(r for ep, r in zip(episodes, ctl_outs) if ep["kind"] == "resolvable" and r["status"] == "RESOLVED")
s_ho = next(r for ep, r in zip(episodes, ctl_outs) if ep["kind"] == "rbac_blocked" and r["status"] == "PARTIAL_HANDOFF")
print(f"样本[正常定位]: status={s_ok['status']} turns={s_ok['turns']} usd={s_ok['usd']} | {s_ok['diagnosis']}")
print(f"样本[熔断交接]: status={s_ho['status']} turns={s_ho['turns']} usd={s_ho['usd']} fp={s_ho['dup_fp']}")
print(f"  facts={s_ho['facts']} | blocked_by={s_ho['blocked_by']}")
print(f"  human_cmd={s_ho['human_cmd']}")
