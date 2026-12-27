"""单侧 95% 置信界。每个用例是一个独立样本，同一用例的多次执行先合并。"""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

type Values = NDArray[np.float64]

# 单侧置信水平。
CONFIDENCE = 0.95
# 重采样次数。
RESAMPLES = 10_000
# 每批计算的重采样次数，限制内存占用。
_BATCH = 500


def bounded_mean_limits(values: Sequence[float], low: float, high: float) -> tuple[float, float]:
    """计算有界数据均值的单侧下界与上界，用于通过率与 0 到 1 的分数。

    使用 Gaffke 界：加入一个最坏取值后随机加权。没有观察到差异时也不会给出零宽度的区间，
    对只取 0 和 1 的数据，它与 Clopper-Pearson 精确界相同。

    Args:
        values: 每个用例的取值。
        low: 可能的最小值。
        high: 可能的最大值。

    Returns:
        下界与上界，各自的置信水平为 95%。
    """
    random, ones = np.random.default_rng(0), np.ones(len(values) + 1)
    data = np.asarray(values, dtype=np.float64)
    # 两列分别加入最小值与最大值。
    padded = np.column_stack([np.append(data, low), np.append(data, high)])
    means = np.concatenate(
        [random.dirichlet(ones, size=_BATCH) @ padded for _ in range(RESAMPLES // _BATCH)]
    )
    lower = np.quantile(means[:, 0], 1 - CONFIDENCE)
    upper = np.quantile(means[:, 1], CONFIDENCE)
    # 浮点误差可能略微超出取值范围。
    return max(float(lower), low), min(float(upper), high)


def resampled_limits(
    groups: Sequence[Values], measure: Callable[[Sequence[Values]], Values]
) -> tuple[float, float]:
    """按用例重采样，计算任意统计量的单侧下界与上界，用于耗时分位数与令牌用量。

    Args:
        groups: 每个组别一个二维数组，行是用例，列是重复执行；各组别的行一一对应。
        measure: 由一批重采样数据计算统计量。输入每组一个三维数组：批次、用例、重复。

    Returns:
        下界与上界，各自的置信水平为 95%。
    """
    random, count = np.random.default_rng(0), len(groups[0])
    results = []
    for _ in range(RESAMPLES // _BATCH):
        chosen = random.integers(count, size=(_BATCH, count))
        results.append(measure([group[chosen] for group in groups]))
    merged = np.concatenate(results)
    return float(np.quantile(merged, 1 - CONFIDENCE)), float(np.quantile(merged, CONFIDENCE))
