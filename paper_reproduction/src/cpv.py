"""中立的 CPV 数学计算；不创建种群、随机数或强化学习状态。"""

from __future__ import annotations

import math
from typing import Any, Sequence


def is_feasible(item: Any) -> bool:
    """按公共解码器口径过滤不可行及非有限目标，不证明完整模型可行性。"""

    return bool(item.plan.get("feasible", False)) and math.isfinite(item.z1) and math.isfinite(item.z2)


def cpv_values(items: Sequence[Any]) -> list[float]:
    """在同一候选集合中计算每个解的 CPV；CPV 越大越好。

    文档式 (56) 的极值按同一目标的所有候选解计算；Z1 最大化、Z2 最小化。
    式 (59) 的损失按 -beta3*(1-l_plus)**beta2 实现，避免负数分数次幂。
    """

    beta1, beta2, beta3 = 0.88, 0.88, 2.25
    rho, eta1, eta2 = 0.5, 0.61, 0.69
    # 两目标的可行 CPV 不低于 -2*beta3；不可行解取更低的固定值，
    # 且不参与极值、熵权或理想点估计，以免 1e12 惩罚扭曲正常尺度。
    result = [-(2.0 * beta3 + 1.0)] * len(items)
    indices = [index for index, item in enumerate(items) if is_feasible(item)]
    if not indices:
        return result
    costs = [(-items[index].z1, items[index].z2) for index in indices]
    normalized = [[0.5, 0.5] for _ in costs]
    for objective in range(2):
        values = [row[objective] for row in costs]
        low, high = min(values), max(values)
        if high > low:
            for row, value in zip(normalized, values):
                row[objective] = (high - value) / (high - low)

    # 熵权：常量目标没有区分信息；两个目标均为常量或仅一个解时回退等权。
    diversities = []
    for objective in range(2):
        values = [row[objective] for row in normalized]
        total = math.fsum(values)
        if len(values) <= 1 or max(values) == min(values) or total == 0:
            diversities.append(0.0)
            continue
        probabilities = [value / total for value in values if value > 0]
        entropy = -math.fsum(value * math.log(value) for value in probabilities) / math.log(len(values))
        diversities.append(max(0.0, 1.0 - entropy))
    total_diversity = math.fsum(diversities)
    weights = [value / total_diversity for value in diversities] if total_diversity > 0 else [0.5, 0.5]
    positive = [max(row[j] for row in normalized) for j in range(2)]
    negative = [min(row[j] for row in normalized) for j in range(2)]
    plus_distances = [[abs(row[j] - positive[j]) for j in range(2)] for row in normalized]
    minus_distances = [[abs(row[j] - negative[j]) for j in range(2)] for row in normalized]
    plus_min, plus_max = min(map(min, plus_distances)), max(map(max, plus_distances))
    minus_min, minus_max = min(map(min, minus_distances)), max(map(max, minus_distances))

    def decision_weight(probability: float, eta: float) -> float:
        return probability ** eta / (probability ** eta + (1.0 - probability) ** eta) ** (1.0 / eta)

    gain_weights = [decision_weight(value, eta1) for value in weights]
    loss_weights = [decision_weight(value, eta2) for value in weights]
    for index, plus, minus in zip(indices, plus_distances, minus_distances):
        value = 0.0
        for objective in range(2):
            grey_plus = 1.0 if plus_max == 0 else (plus_min + rho * plus_max) / (plus[objective] + rho * plus_max)
            grey_minus = 1.0 if minus_max == 0 else (minus_min + rho * minus_max) / (minus[objective] + rho * minus_max)
            gain = (1.0 - grey_minus) ** beta1
            loss = -beta3 * (1.0 - grey_plus) ** beta2
            value += gain * gain_weights[objective] + loss * loss_weights[objective]
        result[index] = value
    return result


def cpv_selection_weights(values: Sequence[float]) -> list[float]:
    """将可能为负的 CPV 转为正轮盘赌权重；不创建或消耗随机数。

    同一次选择的 CPV 必须来自同一个评价集合。平移缩放保持大小关系，
    最低值仍有微小探索概率；全部相同时回退为均匀选择。
    """

    if not values:
        return []
    if not all(math.isfinite(value) for value in values):
        raise ValueError("CPV 选择权重必须来自有限数值。")
    low, high = min(values), max(values)
    if high == low:
        return [1.0] * len(values)
    return [(value - low) / (high - low) + 1e-12 for value in values]


def cpv_transition(parents: Sequence[Any], offspring: Sequence[Any]) -> dict[str, Any]:
    """联合计算配对父子代 CPV，三值用于状态方向，连续差值均值用于奖励。"""

    if not parents or len(parents) != len(offspring):
        raise ValueError("CPV 反馈要求非空且一一对应的父子代。")
    values = cpv_values(list(parents) + list(offspring))
    before, after = values[:len(parents)], values[len(parents):]
    differences = [new - old for old, new in zip(before, after)]
    reward = math.fsum(differences) / len(differences)
    change = 0 if abs(reward) <= 1e-12 else (1 if reward > 0 else -1)
    return {
        "cpv_before": math.fsum(before) / len(before), "cpv_after": math.fsum(after) / len(after),
        "cpv_delta": reward, "cpv_change": change, "reward": reward,
        "parent_feasible": sum(is_feasible(item) for item in parents),
        "offspring_feasible": sum(is_feasible(item) for item in offspring),
    }
