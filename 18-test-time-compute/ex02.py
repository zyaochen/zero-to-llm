# ZTL-18｜后训练｜多想一会儿是否值得 · 日均 100 万混合流量四套思考预算治理方案 ROI 与双架构峰值显存对账模拟器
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
