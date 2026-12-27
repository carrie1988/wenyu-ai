"""检验“不劣化”判据能否通过：前期评审提出的零容差、随样本缩小的容差、固定容差。

用法: python -I zero_margin.py <压测结果>/scale-rounds.json
"""
import json
import random
import statistics as st
import sys

T95_DF7 = 1.895  # 8 轮配对，单侧 95% t 分位
Z95 = 1.645
TRIALS = 20_000
OVERHEAD_LIMIT_MS = 1.0  # 建议的平台自身额外耗时上限


def upper_bound(mean, sd, n, quantile=Z95):
    return mean + quantile * sd / n ** 0.5


def sample(delta, n):
    """直接抽取 n 对差值（标准差为 1）的样本均值与样本标准差。"""
    sd = (random.gammavariate((n - 1) / 2, 2) / (n - 1)) ** 0.5
    return random.gauss(delta, 1 / n ** 0.5), sd


def pass_rate(delta, n, metrics, margin):
    """全部指标同时通过的比例。margin(n) 返回一次试验使用的容差。"""
    passed = sum(
        all(upper_bound(*sample(delta, n), n) <= margin(n) for _ in range(metrics))
        for _ in range(TRIALS)
    )
    return passed / TRIALS


def aa_upper_bound(n):
    """用同样样本量的 A/A 差值上界当容差。"""
    return upper_bound(*sample(0, n), n)


def report_measured(path):
    rows = {(r["rate"], r["replicas"], r["path"], r["round"]): r for r in json.load(open(path))}
    print("实测 SDK - 手写，8 轮配对。正数表示变差，延迟单位 ms")
    for replicas in (1, 2, 4):
        for metric, sign in (("p50_ms", 1), ("p95_ms", 1), ("p99_ms", 1), ("rps", -1)):
            plain = [rows[0, replicas, "plain", r][metric] for r in range(1, 9)]
            sdk = [rows[0, replicas, "sdk", r][metric] for r in range(1, 9)]
            diff = [sign * (s - p) for s, p in zip(sdk, plain)]
            bound = upper_bound(st.mean(diff), st.stdev(diff), 8, T95_DF7)
            verdict = f"零容差{'通过' if bound <= 0 else '待定'}"
            if metric.endswith("_ms"):
                verdict += f" | 上限 1 ms {'通过' if bound <= OVERHEAD_LIMIT_MS else '待定'}"
            print(f"  {replicas} 进程 {metric:7s} 均值={st.mean(diff):+9.3f} 上界={bound:+9.3f} | {verdict}")


def report_simulated():
    print("新旧完全相同，200 对，零容差：")
    for metrics in (1, 3, 6):
        print(f"  {metrics} 个指标: {pass_rate(0, 200, metrics, lambda n: 0):.3f}")
    print("新旧完全相同，容差取同样本量的 A/A 上界：")
    for metrics, n in ((1, 200), (1, 2000), (6, 200), (6, 2000)):
        print(f"  {metrics} 个指标, {n} 对: {pass_rate(0, n, metrics, aa_upper_bound):.3f}")
    print("固定容差 = 0.3 个差值标准差，6 个指标：")
    for delta in (0, 0.3, 0.45):
        rates = ", ".join(f"{n} 对 {pass_rate(delta, n, 6, lambda _: 0.3):.3f}" for n in (100, 160, 200, 400))
        print(f"  真实变差 {delta} 个标准差: {rates}")


if __name__ == "__main__":
    random.seed(7)
    report_measured(sys.argv[1])
    report_simulated()
