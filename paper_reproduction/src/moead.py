"""基于 Tchebycheff 分解与邻域协作的 MOEA/D 多目标求解器。

各子问题独立保留一个候选解，使用 SBX 交叉和多项式变异产生子代。
只调用中立调度评价器，不依赖其他搜索算法，也不调用 Gurobi 求解。
参考：Zhang 和 Li，MOEA/D，IEEE TEC，2007，doi:10.1109/TEVC.2007.892759。
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

try:
    from .model import TerminalData
    from .schedule_evaluator import Evaluation, ScheduleEvaluator
    from .result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
except ImportError:
    from model import TerminalData
    from schedule_evaluator import Evaluation, ScheduleEvaluator
    from result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run


class MOEAD:
    """通过多个偏好不同的标量子问题，协作搜索 Z1 最大、Z2 最小的前沿。"""

    def __init__(
        self,
        data: TerminalData,
        population_size: int = 40,
        generations: int = 100,
        neighborhood_size: int = 10,
        crossover_rate: float = 0.9,
        mutation_rate: float | None = None,
        crossover_eta: float = 20.0,
        mutation_eta: float = 20.0,
        seed: int = 1,
    ) -> None:
        """初始化算法自己的随机数、评价器、子问题权重和固定邻域。"""

        if population_size < 2 or generations < 1 or neighborhood_size < 2:
            raise ValueError("种群及邻域规模至少为 2，迭代代数至少为 1。")
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("交叉概率必须在 [0,1] 内。")
        if not all(math.isfinite(value) and value > 0 for value in (crossover_eta, mutation_eta)):
            raise ValueError("交叉和变异的分布指数必须为有限正数。")
        self.population_size = population_size
        self.generations = generations
        self.neighborhood_size = min(neighborhood_size, population_size)
        self.crossover_rate = crossover_rate
        self.crossover_eta, self.mutation_eta = crossover_eta, mutation_eta
        self.rng = random.Random(seed)
        self.evaluator = ScheduleEvaluator(data)
        self.lower, self.upper = self.evaluator.lower, self.evaluator.upper
        self.dimension = len(self.lower)
        self.mutation_rate = 1.0 / self.dimension if mutation_rate is None else mutation_rate
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("变异概率必须在 [0,1] 内。")

        # 双目标权重沿单位线段均匀分布，两端分别侧重其中一个目标。
        self.weights = [
            (index / (population_size - 1), 1.0 - index / (population_size - 1))
            for index in range(population_size)
        ]
        self.neighborhoods = [
            sorted(
                range(population_size),
                key=lambda other: sum((left - right) ** 2 for left, right in zip(weight, self.weights[other])),
            )[:self.neighborhood_size]
            for weight in self.weights
        ]
        self.ideal = [float("inf"), float("inf")]
        self.observed_max = [-float("inf"), -float("inf")]

    # ------------------------------------------------------------------
    # 模型评价与分解：原始目标不改写，只在内部比较时处理方向和量纲。
    # ------------------------------------------------------------------
    def _evaluate(self, position: Sequence[float]) -> Evaluation:
        """将连续编码转换为调度，并保留原始 Z1、Z2 及可行性标记。"""

        return self.evaluator.evaluate(position)

    @staticmethod
    def _costs(item: Evaluation) -> Tuple[float, float]:
        """只把最大化 Z1 改为最小化 -Z1，不使用 1-Z1。"""

        return -item.z1, item.z2

    def _update_reference(self, item: Evaluation) -> None:
        """仅用可行候选解更新已知理想点和观察到的目标上界。"""

        if not item.plan.get("feasible", False):
            return
        for axis, value in enumerate(self._costs(item)):
            self.ideal[axis] = min(self.ideal[axis], value)
            self.observed_max[axis] = max(self.observed_max[axis], value)

    def _tchebycheff(self, item: Evaluation, weight: Tuple[float, float]) -> float:
        """计算两个加权偏差的最大值，而不是两个原始目标的加权和。"""

        if not item.plan.get("feasible", False):
            return float("inf")
        # 排除不可行惩罚值对尺度的污染；每次比较双方使用同一个参考点和尺度。
        # observed_max 只是已评价解的最大值，不是真实 Pareto 前沿的 nadir 点。
        return max(
            max(weight[axis], 1e-6) * abs(value - self.ideal[axis])
            / max(self.observed_max[axis] - self.ideal[axis], 1e-12)
            for axis, value in enumerate(self._costs(item))
        )

    # ------------------------------------------------------------------
    # 搜索算子：有界模拟二进制交叉（SBX）与多项式变异，不使用 DE 算子。
    # ------------------------------------------------------------------
    def _offspring(self, first: Evaluation, second: Evaluation) -> List[float]:
        """从两个邻域父代产生一个子代，并将所有维度限制在合法编码范围。"""

        child = list(first.position)
        if self.rng.random() < self.crossover_rate:
            for axis, (low, high) in enumerate(zip(self.lower, self.upper)):
                left, right = sorted((first.position[axis], second.position[axis]))
                if high <= low or right - left <= 1e-14 or self.rng.random() > 0.5:
                    continue
                draw = self.rng.random()
                power = 1.0 / (self.crossover_eta + 1.0)
                beta = 1.0 + 2.0 * (left - low) / (right - left)
                alpha = 2.0 - beta ** -(self.crossover_eta + 1.0)
                beta_q = (draw * alpha) ** power if draw <= 1.0 / alpha else (1.0 / (2.0 - draw * alpha)) ** power
                lower_child = 0.5 * (left + right - beta_q * (right - left))
                beta = 1.0 + 2.0 * (high - right) / (right - left)
                alpha = 2.0 - beta ** -(self.crossover_eta + 1.0)
                beta_q = (draw * alpha) ** power if draw <= 1.0 / alpha else (1.0 / (2.0 - draw * alpha)) ** power
                upper_child = 0.5 * (left + right + beta_q * (right - left))
                child[axis] = lower_child if self.rng.random() < 0.5 else upper_child

        for axis, (low, high) in enumerate(zip(self.lower, self.upper)):
            child[axis] = max(low, min(high, child[axis]))
            if high <= low or self.rng.random() >= self.mutation_rate:
                continue
            value = child[axis]
            delta_low, delta_high = (value - low) / (high - low), (high - value) / (high - low)
            draw = self.rng.random()
            power = 1.0 / (self.mutation_eta + 1.0)
            if draw <= 0.5:
                delta = (2.0 * draw + (1.0 - 2.0 * draw) * (1.0 - delta_low) ** (self.mutation_eta + 1.0)) ** power - 1.0
            else:
                delta = 1.0 - (2.0 * (1.0 - draw) + 2.0 * (draw - 0.5) * (1.0 - delta_high) ** (self.mutation_eta + 1.0)) ** power
            child[axis] = max(low, min(high, value + delta * (high - low)))
        return child

    def _update_neighbors(self, population: List[Evaluation], index: int, candidate: Evaluation) -> None:
        """子代按各邻居自己的权重进行比较，只替换其能改善的邻域子问题。"""

        if not candidate.plan.get("feasible", False):
            return
        for neighbor in self.neighborhoods[index]:
            weight = self.weights[neighbor]
            if self._tchebycheff(candidate, weight) <= self._tchebycheff(population[neighbor], weight):
                population[neighbor] = candidate

    # ------------------------------------------------------------------
    # 非支配档案与结果：保存评价过的可行非支配解，不混入不可行惩罚解。
    # ------------------------------------------------------------------
    @staticmethod
    def _dominates(left: Evaluation, right: Evaluation) -> bool:
        """按 Z1 最大化、Z2 最小化判断严格 Pareto 支配关系。"""

        return left.z1 >= right.z1 and left.z2 <= right.z2 and (left.z1 > right.z1 or left.z2 < right.z2)

    def _update_archive(self, archive: Sequence[Evaluation], candidate: Evaluation) -> List[Evaluation]:
        """增量删除被支配解并按双目标去重，避免每次重算所有解之间的关系。"""

        if not candidate.plan.get("feasible", False) or not (math.isfinite(candidate.z1) and math.isfinite(candidate.z2)):
            return list(archive)
        if any((item.z1, item.z2) == (candidate.z1, candidate.z2) or self._dominates(item, candidate) for item in archive):
            return list(archive)
        return [item for item in archive if not self._dominates(candidate, item)] + [candidate]

    @staticmethod
    def _ideal_solution(archive: Sequence[Evaluation]) -> Evaluation:
        """选择归一化距离正理想点最近的折中解，输出的目标值仍为原始数值。"""

        if not archive:
            raise ValueError("MOEA/D 未找到可行调度，不能输出不可行惩罚值作为求解结果。")
        z1_low, z1_high = min(item.z1 for item in archive), max(item.z1 for item in archive)
        z2_low, z2_high = min(item.z2 for item in archive), max(item.z2 for item in archive)
        return min(archive, key=lambda item: math.hypot(
            0.0 if z1_high == z1_low else (z1_high - item.z1) / (z1_high - z1_low),
            0.0 if z2_high == z2_low else (item.z2 - z2_low) / (z2_high - z2_low),
        ))

    def solve(self, time_limit: float | None = None) -> Dict[str, Any]:
        """初始化全部子问题后执行邻域进化，返回可行 Pareto 档案与折中解。"""

        if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
            raise ValueError("求解时间限制必须为有限非负数。")
        started = time.perf_counter()
        self.ideal = [float("inf"), float("inf")]
        self.observed_max = [-float("inf"), -float("inf")]
        population = [
            self._evaluate([self.rng.uniform(low, high) for low, high in zip(self.lower, self.upper)])
            for _ in range(self.population_size)
        ]
        archive: List[Evaluation] = []
        for item in population:
            self._update_reference(item)
            archive = self._update_archive(archive, item)
        evaluations, completed = self.population_size, 0

        for generation in range(self.generations):
            # 逐子问题检查时间；单次调度评价不可中断，初始化种群也必须先完成。
            for index in self.rng.sample(range(self.population_size), self.population_size):
                if time_limit is not None and time.perf_counter() - started >= time_limit:
                    break
                first, second = self.rng.sample(self.neighborhoods[index], 2)
                candidate = self._evaluate(self._offspring(population[first], population[second]))
                evaluations += 1
                self._update_reference(candidate)
                self._update_neighbors(population, index, candidate)
                archive = self._update_archive(archive, candidate)
            else:
                # 只有全部子问题都完成一次更新，才计为完整的一代。
                completed = generation + 1
                continue
            break

        selected = self._ideal_solution(archive)
        return {
            "selected": selected, "pareto_front": archive, "population": population,
            "generations": completed, "function_evaluations": evaluations,
            "runtime_seconds": time.perf_counter() - started,
        }


def solve_instance(
    instance_id: int,
    data: TerminalData,
    log_path: str | Path,
    solution_path: str | Path,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    show_console: bool = True,
    seed: int | None = get_default_seed(MOEAD),
    metric_config_path: str | Path | None = None,
    data_seed: int | None = None,
) -> Dict[str, Any]:
    """运行独立的 MOEA/D，完整前沿交由公共模块进行最终评价和保存。"""

    run_clock = start_run()
    del mip_gap
    log_path, solution_path = Path(log_path), Path(solution_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    # 命令行/Python 显式参数优先；未指定时沿用算法定义中的默认种子。
    seed = resolve_seed("moead", instance_id, seed, default_seed=get_default_seed(MOEAD))
    outcome = MOEAD(data, seed=seed).solve(time_limit)
    selected: Evaluation = outcome["selected"]
    log_path.write_text(
        f"method=MOEA/D\ndecomposition=Tchebycheff\nvariation=SBX+polynomial_mutation\n"
        f"generations={outcome['generations']}\nfunction_evaluations={outcome['function_evaluations']}\n"
        f"pareto_front_size={len(outcome['pareto_front'])}\nz1={selected.z1:.8f}\nz2={selected.z2:.8f}\n",
        encoding="utf-8",
    )
    if show_console:
        print(f"MOEA/D 完成：迭代 {outcome['generations']} 代，Pareto 前沿 {len(outcome['pareto_front'])} 个解。")
    result = {
        "instance_id": instance_id, "optimization_method": "moead", "status": "HEURISTIC_COMPLETED",
        "seed": seed, "pareto_front": outcome["pareto_front"],
        "runtime_seconds": outcome["runtime_seconds"], "pareto_front_size": len(outcome["pareto_front"]),
        "objectives": {"z1_original_value": selected.z1, "z1_prime_value": None, "z2_operating_cost": selected.z2},
    }
    return save_run(finish_run(result, run_clock), data, log_path, solution_path, metric_config_path, data_seed)
