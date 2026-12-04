"""CPT-QLMOPSO 多目标启发式求解器。

粒子编码为 AYC 分区边界、直接换装任务贝位及任务优先级。解码器使用最早可用
车辆贪心规则构造调度，并在不同 AYC 的相邻任务间加入安全时间间隔。本模块是
对 model.py 数学模型的启发式近似求解，不调用 Gurobi。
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


class CPTQLMOPSO:
    """实现 CPT 外部档案、Q-learning 参数控制和多目标粒子群搜索。"""

    # 表 II 的五组动作：(惯性权重，个体学习因子，群体学习因子)。
    ACTIONS: Tuple[Tuple[float, float, float], ...] = (
        (1.0, 2.5, 0.5), (0.8, 2.0, 1.0), (0.6, 1.5, 1.5),
        (0.4, 1.0, 2.0), (0.2, 0.5, 2.5),
    )

    def __init__(self, data: TerminalData, particles: int = 40, iterations: int = 100, seed: int = 2026) -> None:
        """初始化算法参数与长度为 |I2|+|I|+1 的连续编码范围。"""

        self.data, self.particles, self.iterations = data, particles, iterations
        self.rng = random.Random(seed)
        self.evaluator = ScheduleEvaluator(data)
        self.lower = self.evaluator.lower
        self.upper = self.evaluator.upper

    def _evaluate(self, position: Sequence[float]) -> Evaluation:
        """独立搜索只调用中立评价器，不包含重复的调度解码实现。"""

        return self.evaluator.evaluate(position)

    @staticmethod
    def _dominates(left: Evaluation, right: Evaluation) -> bool:
        """按 Z1 最大化、Z2 最小化的方向判断 Pareto 支配关系。"""

        return left.z1 >= right.z1 and left.z2 <= right.z2 and (left.z1 > right.z1 or left.z2 < right.z2)

    def _cpv(self, items: Sequence[Evaluation]) -> List[float]:
        """按公式 (56)-(62) 计算 CPT 累积前景值，较大值更适合作为领导者。"""

        if len(items) <= 1:
            return [0.0] * len(items)
        costs, rewards = [[-item.z1, item.z2] for item in items], [[0.5, 0.5] for _ in items]
        for objective in range(2):
            values = [row[objective] for row in costs]
            low, high = min(values), max(values)
            if high > low:
                for index, value in enumerate(values):
                    rewards[index][objective] = (high - value) / (high - low)
        ideal, negative = [max(row[j] for row in rewards) for j in range(2)], [min(row[j] for row in rewards) for j in range(2)]
        maximum = max(abs(row[j] - point[j]) for row in rewards for point in (ideal, negative) for j in range(2))
        result: List[float] = []
        for row in rewards:
            value = 0.0
            for objective in range(2):
                plus, minus = abs(row[objective] - ideal[objective]), abs(row[objective] - negative[objective])
                grey_plus = 1.0 if maximum == 0 else 0.5 * maximum / (plus + 0.5 * maximum)
                grey_minus = 1.0 if maximum == 0 else 0.5 * maximum / (minus + 0.5 * maximum)
                value += 0.5 * ((1.0 - grey_minus) ** 0.88 - 2.25 * (1.0 - grey_plus) ** 0.88)
            result.append(value)
        return result

    def _archive(self, archive: Sequence[Evaluation], candidates: Sequence[Evaluation]) -> List[Evaluation]:
        """合并候选解，保留非支配解，并用 CPT 值限制档案容量。"""

        # 不可行/非有限个体不能成为 Pareto 解，相同目标点只保留一份。
        unique = {}
        for item in list(archive) + list(candidates):
            if item.plan.get("feasible", False) and math.isfinite(item.z1) and math.isfinite(item.z2):
                unique.setdefault((item.z1, item.z2), item)
        all_items = list(unique.values())
        result = [item for index, item in enumerate(all_items) if not any(
            self._dominates(other, item) for other_index, other in enumerate(all_items) if other_index != index
        )]
        while len(result) > 80:
            values = self._cpv(result)
            result.pop(min(range(len(result)), key=lambda index: values[index]))
        return result

    def solve(self, time_limit: float | None = None) -> Dict[str, Any]:
        """迭代更新粒子、个人最优和外部档案，返回 CPT 选中的折中解。"""

        started = time.perf_counter()
        positions = [[self.rng.uniform(low, high) for low, high in zip(self.lower, self.upper)] for _ in range(self.particles)]
        velocities = [[self.rng.uniform(-0.2 * (high - low), 0.2 * (high - low)) for low, high in zip(self.lower, self.upper)] for _ in positions]
        evaluations = [self._evaluate(position) for position in positions]
        best, archive = list(evaluations), self._archive([], evaluations)
        q_tables = [[[[0.0] * 5 for _ in range(4)] for _ in range(4)] for _ in positions]
        completed = 0
        for iteration in range(self.iterations):
            if time_limit is not None and time.perf_counter() - started >= time_limit:
                break
            values = self._cpv(evaluations)
            # 尚无可行档案时仍可借当前种群探索，但不能把这些个体当作输出前沿。
            leaders = archive or evaluations
            baseline = min(self._cpv(leaders))
            archive_values = self._cpv(leaders)
            next_positions, choices = [], []
            for index, position in enumerate(positions):
                leader_index = self.rng.choices(range(len(leaders)), weights=[item - baseline + 1e-9 for item in archive_values])[0]
                leader = leaders[leader_index]
                distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(position, leader.position)))
                space = math.sqrt(sum((high - low) ** 2 for low, high in zip(self.lower, self.upper)))
                state = min(3, int(min(distance / max(space, 1e-12), 0.999) * 4)), 0
                epsilon = max(0.05, 0.2 * (1.0 - iteration / self.iterations))
                action = self.rng.randrange(5) if self.rng.random() < epsilon else max(range(5), key=lambda item: q_tables[index][state[0]][state[1]][item])
                inertia, c1, c2 = self.ACTIONS[action]
                candidate: List[float] = []
                for axis, value in enumerate(position):
                    span = self.upper[axis] - self.lower[axis]
                    velocity = inertia * velocities[index][axis] + c1 * self.rng.random() * (best[index].position[axis] - value) + c2 * self.rng.random() * (leader.position[axis] - value)
                    velocities[index][axis] = max(-0.2 * span, min(0.2 * span, velocity))
                    candidate.append(max(self.lower[axis], min(self.upper[axis], value + velocities[index][axis])))
                next_positions.append(candidate)
                choices.append((state, action))
            next_evaluations = [self._evaluate(position) for position in next_positions]
            next_values = self._cpv(next_evaluations)
            for index, candidate in enumerate(next_evaluations):
                if self._dominates(candidate, best[index]) or (not self._dominates(best[index], candidate) and self.rng.random() <= 0.5):
                    best[index] = candidate
                state, action = choices[index]
                old = q_tables[index][state[0]][state[1]][action]
                q_tables[index][state[0]][state[1]][action] = 0.8 * old + 0.2 * (next_values[index] - values[index] + 0.9 * max(q_tables[index][state[0]][state[1]]))
            positions, evaluations, archive, completed = next_positions, next_evaluations, self._archive(archive, next_evaluations), iteration + 1
        if not archive:
            raise ValueError("CPT-QLMOPSO 未找到可行 Pareto 解，不能输出惩罚个体作为折中解。")
        values = self._cpv(archive)
        index = max(range(len(archive)), key=lambda item: values[item])
        return {"selected": archive[index], "selected_cpv": values[index], "archive": archive, "iterations": completed, "runtime_seconds": time.perf_counter() - started}


def solve_instance(instance_id: int, data: TerminalData, log_path: str | Path, solution_path: str | Path, time_limit: float | None = None, mip_gap: float | None = None, show_console: bool = True, seed: int | None = get_default_seed(CPTQLMOPSO), metric_config_path: str | Path | None = None, data_seed: int | None = None) -> Dict[str, Any]:
    """运行 CPT-QLMOPSO，并把 CPT 选定的 Pareto 折中解保存为 CSV。"""

    run_clock = start_run()
    del mip_gap
    log_path, solution_path = Path(log_path), Path(solution_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    # 命令行/Python 显式参数优先；未指定时沿用算法定义中的默认种子。
    seed = resolve_seed("cpt-qlmopso", instance_id, seed, default_seed=get_default_seed(CPTQLMOPSO))
    outcome = CPTQLMOPSO(data, seed=seed).solve(time_limit)
    selected: Evaluation = outcome["selected"]
    log_path.write_text(
        f"method=CPT-QLMOPSO\niterations={outcome['iterations']}\narchive_size={len(outcome['archive'])}\n"
        f"selected_cpv={outcome['selected_cpv']:.8f}\nz1={selected.z1:.8f}\nz2={selected.z2:.8f}\n",
        encoding="utf-8",
    )
    if show_console:
        print(f"CPT-QLMOPSO 完成：迭代 {outcome['iterations']} 次，Pareto 档案 {len(outcome['archive'])} 个解。")
    result = {
        "instance_id": instance_id, "optimization_method": "cpt-qlmopso", "status": "HEURISTIC_COMPLETED",
        "seed": seed, "pareto_front": outcome["archive"],
        "runtime_seconds": outcome["runtime_seconds"], "pareto_archive_size": len(outcome["archive"]),
        "objectives": {"z1_original_value": selected.z1, "z1_prime_value": None, "z2_operating_cost": selected.z2},
    }
    return save_run(finish_run(result, run_clock), data, log_path, solution_path, metric_config_path, data_seed)
