# ZTL-23｜系统｜把模型部署成服务 · 四代架构 16K 跨机 RDMA 传输耗时、xPyD 配比及含潮汐因子百万词元真实成本核算器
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
