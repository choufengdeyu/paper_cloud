"""经典多目标粒子群优化算法求解器。

本模块使用固定 PSO 参数、个人最优位置和 Pareto 外部档案搜索 Z1 最大化、
Z2 最小化问题。只调用算法无关的调度评价模块，不依赖其他粒子群算法。
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    from .schedule_evaluator import Evaluation, ScheduleEvaluator
    from .model import TerminalData
    from .result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
except ImportError:
    from schedule_evaluator import Evaluation, ScheduleEvaluator
    from model import TerminalData
    from result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run


class MOPSO:
    """使用外部非支配档案和拥挤距离领导者选择的经典 MOPSO。"""

    def __init__(
        self,
        data: TerminalData,
        particles: int = 40,
        iterations: int = 100,
        archive_size: int = 80,
        inertia: float = 0.7,
        cognitive: float = 1.5,
        social: float = 1.5,
        seed: int = 1,
    ) -> None:
        """初始化粒子群规模、固定 PSO 参数和共享模型评估器。"""

        if particles < 2 or iterations < 1 or archive_size < 2:
            raise ValueError("粒子数和档案容量至少为 2，迭代次数至少为 1。")
        self.particles = particles
        self.iterations = iterations
        self.archive_size = archive_size
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social
        self.rng = random.Random(seed)
        self.evaluator = ScheduleEvaluator(data)
        self.lower = self.evaluator.lower
        self.upper = self.evaluator.upper
        self.dimension = len(self.lower)

    def _evaluate(self, position: Sequence[float]) -> Evaluation:
        """将粒子连续位置解码为调度方案并计算 Z1、Z2。"""

        return self.evaluator.evaluate(position)

    @staticmethod
    def _dominates(left: Evaluation, right: Evaluation) -> bool:
        """判断左解是否在 Z1 最大化、Z2 最小化意义下支配右解。"""

        return (
            left.z1 >= right.z1
            and left.z2 <= right.z2
            and (left.z1 > right.z1 or left.z2 < right.z2)
        )

    @staticmethod
    def _crowding(archive: Sequence[Evaluation]) -> List[float]:
        """计算外部档案的拥挤距离，较大值表示目标空间更稀疏。"""

        distances = [0.0] * len(archive)
        if len(archive) <= 2:
            return [float("inf")] * len(archive)
        for objective in ("z1", "z2"):
            order = sorted(
                range(len(archive)),
                key=lambda index: getattr(archive[index], objective),
            )
            distances[order[0]] = distances[order[-1]] = float("inf")
            low = getattr(archive[order[0]], objective)
            high = getattr(archive[order[-1]], objective)
            if high == low:
                continue
            for before, current, after in zip(order, order[1:-1], order[2:]):
                distances[current] += (
                    getattr(archive[after], objective)
                    - getattr(archive[before], objective)
                ) / (high - low)
        return distances

    def _update_archive(
        self,
        archive: Sequence[Evaluation],
        candidates: Sequence[Evaluation],
    ) -> List[Evaluation]:
        """合并候选解，去除重复及被支配解，并按拥挤距离裁剪档案。"""

        unique: Dict[tuple[float, float], Evaluation] = {}
        for item in list(archive) + list(candidates):
            if not item.plan.get("feasible", False) or not (math.isfinite(item.z1) and math.isfinite(item.z2)):
                continue
            unique.setdefault((round(item.z1, 12), round(item.z2, 12)), item)
        items = list(unique.values())
        result = [
            item
            for index, item in enumerate(items)
            if not any(
                self._dominates(other, item)
                for other_index, other in enumerate(items)
                if other_index != index
            )
        ]
        while len(result) > self.archive_size:
            crowding = self._crowding(result)
            finite = [
                index
                for index, value in enumerate(crowding)
                if not math.isinf(value)
            ]
            remove_index = min(
                finite or range(len(result)),
                key=lambda index: crowding[index],
            )
            result.pop(remove_index)
        return result

    def _leader(self, archive: Sequence[Evaluation]) -> Evaluation:
        """通过拥挤距离二元锦标赛选择全局领导粒子。"""

        if len(archive) == 1:
            return archive[0]
        first, second = self.rng.sample(range(len(archive)), 2)
        crowding = self._crowding(archive)
        return archive[first] if crowding[first] >= crowding[second] else archive[second]

    def _update_personal_best(
        self,
        old: Evaluation,
        candidate: Evaluation,
    ) -> Evaluation:
        """按 Pareto 支配更新个人最优；互不支配时随机保留一个。"""

        if self._dominates(candidate, old):
            return candidate
        if self._dominates(old, candidate):
            return old
        return candidate if self.rng.random() < 0.5 else old

    @staticmethod
    def _ideal_solution(archive: Sequence[Evaluation]) -> Evaluation:
        """选择归一化后距离正理想点最近的 Pareto 折中解。"""

        if not archive:
            raise ValueError("MOPSO 未找到可行 Pareto 解，不能输出惩罚个体作为折中解。")
        z1_values = [item.z1 for item in archive]
        z2_values = [item.z2 for item in archive]
        z1_low, z1_high = min(z1_values), max(z1_values)
        z2_low, z2_high = min(z2_values), max(z2_values)

        def distance(item: Evaluation) -> float:
            z1_cost = (
                0.0
                if z1_high == z1_low
                else (z1_high - item.z1) / (z1_high - z1_low)
            )
            z2_cost = (
                0.0
                if z2_high == z2_low
                else (item.z2 - z2_low) / (z2_high - z2_low)
            )
            return math.hypot(z1_cost, z2_cost)

        return min(archive, key=distance)

    def solve(self, time_limit: float | None = None) -> Dict[str, Any]:
        """执行经典 MOPSO，返回外部 Pareto 档案及其代表性折中解。"""

        started_at = time.perf_counter()
        positions = [
            [
                self.rng.uniform(low, high)
                for low, high in zip(self.lower, self.upper)
            ]
            for _ in range(self.particles)
        ]
        velocities = [
            [
                self.rng.uniform(-0.2 * (high - low), 0.2 * (high - low))
                for low, high in zip(self.lower, self.upper)
            ]
            for _ in range(self.particles)
        ]
        evaluations = [self._evaluate(position) for position in positions]
        personal_best = list(evaluations)
        archive = self._update_archive([], evaluations)
        completed = 0

        for iteration in range(self.iterations):
            if time_limit is not None and time.perf_counter() - started_at >= time_limit:
                break
            next_positions: List[List[float]] = []
            for particle_index, position in enumerate(positions):
                leader = self._leader(archive or evaluations)
                candidate: List[float] = []
                for dimension, value in enumerate(position):
                    span = self.upper[dimension] - self.lower[dimension]
                    velocity = (
                        self.inertia * velocities[particle_index][dimension]
                        + self.cognitive
                        * self.rng.random()
                        * (personal_best[particle_index].position[dimension] - value)
                        + self.social
                        * self.rng.random()
                        * (leader.position[dimension] - value)
                    )
                    velocities[particle_index][dimension] = max(
                        -0.2 * span,
                        min(0.2 * span, velocity),
                    )
                    candidate.append(
                        max(
                            self.lower[dimension],
                            min(
                                self.upper[dimension],
                                value + velocities[particle_index][dimension],
                            ),
                        )
                    )
                next_positions.append(candidate)

            next_evaluations = [
                self._evaluate(position) for position in next_positions
            ]
            personal_best = [
                self._update_personal_best(old, candidate)
                for old, candidate in zip(personal_best, next_evaluations)
            ]
            archive = self._update_archive(archive, next_evaluations)
            positions, evaluations = next_positions, next_evaluations
            completed = iteration + 1

        selected = self._ideal_solution(archive)
        return {
            "selected": selected,
            "archive": archive,
            "iterations": completed,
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
    seed: int | None = get_default_seed(MOPSO),
    metric_config_path: str | Path | None = None,
    data_seed: int | None = None,
) -> Dict[str, Any]:
    """运行经典 MOPSO，并将选定 Pareto 折中解保存为 CSV。"""

    run_clock = start_run()
    del mip_gap
    log_path, solution_path = Path(log_path), Path(solution_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    # 命令行/Python 显式参数优先；未指定时沿用算法定义中的默认种子。
    seed = resolve_seed("mopso", instance_id, seed, default_seed=get_default_seed(MOPSO))
    outcome = MOPSO(data, seed=seed).solve(time_limit)
    selected: Evaluation = outcome["selected"]
    log_path.write_text(
        f"method=MOPSO\niterations={outcome['iterations']}\n"
        f"archive_size={len(outcome['archive'])}\n"
        f"z1={selected.z1:.8f}\nz2={selected.z2:.8f}\n",
        encoding="utf-8",
    )
    if show_console:
        print(
            f"MOPSO 完成：迭代 {outcome['iterations']} 次，"
            f"Pareto 档案 {len(outcome['archive'])} 个解。"
        )
    result = {
        "instance_id": instance_id,
        "optimization_method": "mopso",
        "seed": seed, "pareto_front": outcome["archive"],
        "status": "HEURISTIC_COMPLETED",
        "runtime_seconds": outcome["runtime_seconds"],
        "pareto_archive_size": len(outcome["archive"]),
        "objectives": {
            "z1_original_value": selected.z1,
            "z1_prime_value": None,
            "z2_operating_cost": selected.z2,
        },
    }
    return save_run(finish_run(result, run_clock), data, log_path, solution_path, metric_config_path, data_seed)
