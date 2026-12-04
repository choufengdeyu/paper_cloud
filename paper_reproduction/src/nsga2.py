"""NSGA-II 多目标遗传算法求解器。

本模块使用非支配排序、拥挤距离、锦标赛选择、实数交叉和高斯变异搜索模型的
连续编码。只调用算法无关的调度评价模块，不依赖其他算法的搜索与运行状态。
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

try:
    from .schedule_evaluator import Evaluation, ScheduleEvaluator
    from .model import TerminalData
    from .result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
except ImportError:
    from schedule_evaluator import Evaluation, ScheduleEvaluator
    from model import TerminalData
    from result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run


class NSGA2:
    """使用实数编码求解 Z1 最大化、Z2 最小化问题的 NSGA-II 算法。"""

    def __init__(
        self,
        data: TerminalData,
        population_size: int = 40,
        generations: int = 100,
        crossover_rate: float = 0.9,
        mutation_rate: float | None = None,
        seed: int = 1,
    ) -> None:
        """初始化种群规模、遗传算子参数和共享的模型评估器。"""

        if population_size < 2 or generations < 1:
            raise ValueError("种群规模至少为 2，迭代代数至少为 1。")
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.rng = random.Random(seed)
        self.evaluator = ScheduleEvaluator(data)
        self.dimension = len(self.evaluator.lower)
        self.mutation_rate = mutation_rate if mutation_rate is not None else 1.0 / self.dimension

    def _evaluate(self, position: Sequence[float]) -> Evaluation:
        """调用共享解码器，生成调度并计算 Z1、Z2。"""

        return self.evaluator.evaluate(position)

    @staticmethod
    def _dominates(left: Evaluation, right: Evaluation) -> bool:
        """判断左侧个体是否在 Z1 最大化、Z2 最小化方向支配右侧个体。"""

        return left.z1 >= right.z1 and left.z2 <= right.z2 and (
            left.z1 > right.z1 or left.z2 < right.z2
        )

    def _sort_fronts(self, population: Sequence[Evaluation]) -> Tuple[List[List[int]], List[int]]:
        """执行快速非支配排序，返回每个 Pareto 前沿及个体等级。"""

        dominates: List[List[int]] = [[] for _ in population]
        dominated_count = [0] * len(population)
        ranks = [0] * len(population)
        first_front: List[int] = []
        for left_index, left in enumerate(population):
            for right_index, right in enumerate(population):
                if left_index == right_index:
                    continue
                if self._dominates(left, right):
                    dominates[left_index].append(right_index)
                elif self._dominates(right, left):
                    dominated_count[left_index] += 1
            if dominated_count[left_index] == 0:
                first_front.append(left_index)
        fronts = [first_front]
        rank = 0
        while fronts[rank]:
            next_front: List[int] = []
            for left_index in fronts[rank]:
                for right_index in dominates[left_index]:
                    dominated_count[right_index] -= 1
                    if dominated_count[right_index] == 0:
                        ranks[right_index] = rank + 1
                        next_front.append(right_index)
            rank += 1
            fronts.append(next_front)
        return fronts[:-1], ranks

    @staticmethod
    def _crowding(front: Sequence[int], population: Sequence[Evaluation]) -> Dict[int, float]:
        """计算一个 Pareto 前沿的拥挤距离，保护边界解的多样性。"""

        distances = {index: 0.0 for index in front}
        if len(front) <= 2:
            return {index: float("inf") for index in front}
        for objective in range(2):
            ordered = sorted(
                front,
                key=lambda index: population[index].z1 if objective == 0 else population[index].z2,
            )
            distances[ordered[0]] = distances[ordered[-1]] = float("inf")
            low = population[ordered[0]].z1 if objective == 0 else population[ordered[0]].z2
            high = population[ordered[-1]].z1 if objective == 0 else population[ordered[-1]].z2
            if high == low:
                continue
            for previous, current, following in zip(ordered, ordered[1:-1], ordered[2:]):
                before = population[previous].z1 if objective == 0 else population[previous].z2
                after = population[following].z1 if objective == 0 else population[following].z2
                distances[current] += abs(after - before) / (high - low)
        return distances

    def _ranking(self, population: Sequence[Evaluation]) -> Tuple[List[int], Dict[int, float], List[List[int]]]:
        """统一生成用于选择和环境保留的等级、拥挤距离和前沿。"""

        fronts, ranks = self._sort_fronts(population)
        crowding: Dict[int, float] = {}
        for front in fronts:
            crowding.update(self._crowding(front, population))
        return ranks, crowding, fronts

    def _tournament(self, population: Sequence[Evaluation], ranks: Sequence[int], crowding: Dict[int, float]) -> Evaluation:
        """通过等级优先、拥挤距离次优先的二元锦标赛选择父代。"""

        first, second = self.rng.sample(range(len(population)), 2)
        if ranks[first] < ranks[second]:
            return population[first]
        if ranks[second] < ranks[first]:
            return population[second]
        return population[first] if crowding[first] >= crowding[second] else population[second]

    def _offspring(self, first: Evaluation, second: Evaluation) -> List[List[float]]:
        """对实数编码执行混合交叉和高斯变异，得到两个子代位置。"""

        first_child, second_child = list(first.position), list(second.position)
        if self.rng.random() <= self.crossover_rate:
            for index in range(self.dimension):
                alpha = self.rng.uniform(-0.25, 1.25)
                first_child[index] = alpha * first.position[index] + (1.0 - alpha) * second.position[index]
                second_child[index] = alpha * second.position[index] + (1.0 - alpha) * first.position[index]
        for child in (first_child, second_child):
            for index in range(self.dimension):
                if self.rng.random() <= self.mutation_rate:
                    span = self.evaluator.upper[index] - self.evaluator.lower[index]
                    child[index] += self.rng.gauss(0.0, 0.1 * span)
                child[index] = max(self.evaluator.lower[index], min(self.evaluator.upper[index], child[index]))
        return [first_child, second_child]

    def _environmental_selection(self, combined: Sequence[Evaluation]) -> List[Evaluation]:
        """按前沿等级和拥挤距离从父代加子代中保留下一代种群。"""

        _, crowding, fronts = self._ranking(combined)
        next_population: List[Evaluation] = []
        for front in fronts:
            remaining = self.population_size - len(next_population)
            if len(front) <= remaining:
                next_population.extend(combined[index] for index in front)
                continue
            selected = sorted(front, key=lambda index: crowding[index], reverse=True)[:remaining]
            next_population.extend(combined[index] for index in selected)
            break
        return next_population

    def solve(self, time_limit: float | None = None) -> Dict[str, Any]:
        """运行 NSGA-II，返回第一非支配前沿和其代表性折中解。"""

        started_at = time.perf_counter()
        population = [
            self._evaluate([
                self.rng.uniform(low, high)
                for low, high in zip(self.evaluator.lower, self.evaluator.upper)
            ])
            for _ in range(self.population_size)
        ]
        completed = 0
        for generation in range(self.generations):
            if time_limit is not None and time.perf_counter() - started_at >= time_limit:
                break
            ranks, crowding, _ = self._ranking(population)
            children: List[Evaluation] = []
            while len(children) < self.population_size:
                first = self._tournament(population, ranks, crowding)
                second = self._tournament(population, ranks, crowding)
                children.extend(self._evaluate(position) for position in self._offspring(first, second))
            population = self._environmental_selection(list(population) + children[:self.population_size])
            completed = generation + 1

        # 输出前沿只允许可行、有限且目标互异的解；不把惩罚解当作 Pareto 解。
        feasible = [item for item in population if item.plan.get("feasible", False)
                    and math.isfinite(item.z1) and math.isfinite(item.z2)]
        if not feasible:
            raise ValueError("NSGA-II 未找到可行 Pareto 解，不能输出惩罚个体作为折中解。")
        _, _, fronts = self._ranking(feasible)
        unique = {}
        for index in fronts[0]:
            item = feasible[index]
            unique.setdefault((item.z1, item.z2), item)
        pareto_front = list(unique.values())
        z1_values = [item.z1 for item in pareto_front]
        z2_values = [item.z2 for item in pareto_front]
        z1_low, z1_high = min(z1_values), max(z1_values)
        z2_low, z2_high = min(z2_values), max(z2_values)

        # 选择距离正理想点最近的解作为单行结果，完整前沿仍保留在返回值中。
        def ideal_distance(item: Evaluation) -> float:
            z1_cost = 0.0 if z1_high == z1_low else (z1_high - item.z1) / (z1_high - z1_low)
            z2_cost = 0.0 if z2_high == z2_low else (item.z2 - z2_low) / (z2_high - z2_low)
            return math.hypot(z1_cost, z2_cost)

        selected = min(pareto_front, key=ideal_distance)
        return {
            "selected": selected,
            "pareto_front": pareto_front,
            "generations": completed,
            "runtime_seconds": time.perf_counter() - started_at,
        }


def solve_instance(
    instance_id: int,
    data: TerminalData,
    log_path: str | Path,
    solution_path: str | Path,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    show_console: bool = True,
    seed: int | None = get_default_seed(NSGA2),
    metric_config_path: str | Path | None = None,
    data_seed: int | None = None,
) -> Dict[str, Any]:
    """运行 NSGA-II，并把选定的 Pareto 折中解保存为 CSV。"""

    run_clock = start_run()
    del mip_gap
    log_path, solution_path = Path(log_path), Path(solution_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    # 命令行/Python 显式参数优先；未指定时沿用算法定义中的默认种子。
    seed = resolve_seed("nsga2", instance_id, seed, default_seed=get_default_seed(NSGA2))
    outcome = NSGA2(data, seed=seed).solve(time_limit)
    selected: Evaluation = outcome["selected"]
    log_path.write_text(
        f"method=NSGA-II\ngenerations={outcome['generations']}\npareto_front_size={len(outcome['pareto_front'])}\n"
        f"z1={selected.z1:.8f}\nz2={selected.z2:.8f}\n",
        encoding="utf-8",
    )
    if show_console:
        print(f"NSGA-II 完成：迭代 {outcome['generations']} 代，Pareto 前沿 {len(outcome['pareto_front'])} 个解。")
    result = {
        "instance_id": instance_id,
        "optimization_method": "nsga2",
        "seed": seed, "pareto_front": outcome["pareto_front"],
        "status": "HEURISTIC_COMPLETED",
        "runtime_seconds": outcome["runtime_seconds"],
        "pareto_front_size": len(outcome["pareto_front"]),
        "objectives": {"z1_original_value": selected.z1, "z1_prime_value": None, "z2_operating_cost": selected.z2},
    }
    return save_run(finish_run(result, run_clock), data, log_path, solution_path, metric_config_path, data_seed)
