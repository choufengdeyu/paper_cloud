"""以个人最优改善率学习粒子群参数的独立多目标求解器。"""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

try:
    from .indicators import nondominated_points
    from .model import TerminalData
    from .result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
    from .schedule_evaluator import Evaluation, ScheduleEvaluator
except ImportError:
    from indicators import nondominated_points
    from model import TerminalData
    from result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
    from schedule_evaluator import Evaluation, ScheduleEvaluator


class QLMOPSO:
    """每代由全群共用的 Q 表选择一组惯性、个体和群体学习因子。"""

    ACTIONS = (
        (0.7, 1.5, 1.5),  # 经典 MOPSO 基准
        (0.9, 1.5, 1.5),  # 高惯性
        (0.4, 1.5, 1.5),  # 低惯性
        (0.7, 2.0, 1.0),  # 偏向个人最优
        (0.7, 1.0, 2.0),  # 偏向群体领导者
    )
    HISTORY_FIELDS = (
        "iteration", "state", "action", "w", "c1", "c2", "epsilon",
        "evaluated", "improved", "reward", "next_state", "terminal",
        "q_before", "q_after", "archive_size",
    )

    def __init__(
        self, data: TerminalData, particles: int = 40, iterations: int = 100,
        archive_size: int = 80, seed: int = 1,
    ) -> None:
        if particles < 2 or iterations < 1 or archive_size < 2:
            raise ValueError("粒子数和档案容量至少为 2，迭代次数至少为 1。")
        self.particles, self.iterations, self.archive_size = particles, iterations, archive_size
        self.seed = seed
        self.evaluator = ScheduleEvaluator(data)
        self.bounds = tuple(zip(self.evaluator.lower, self.evaluator.upper))
        self.velocity_limits = tuple(0.2 * (high - low) for low, high in self.bounds)
        self._reset_learning()

    def _reset_learning(self) -> None:
        # 策略与粒子运动使用不同随机数流，动作抽样不消耗运动随机数。
        self.rng = random.Random(self.seed)
        self.policy_rng = random.Random(f"qlmopso-policy:{self.seed}")
        self.q_table = [[0.0] * len(self.ACTIONS) for _ in range(3)]

    def _evaluate(self, position: Sequence[float]) -> Evaluation:
        return self.evaluator.evaluate(position)

    @staticmethod
    def _feasible(point: Evaluation) -> bool:
        return bool(point.plan.get("feasible")) and math.isfinite(point.z1) and math.isfinite(point.z2)

    @classmethod
    def _improves(cls, candidate: Evaluation, old: Evaluation) -> bool:
        """严格支配旧个人最优才算改善；可行解优先于不可行解。"""
        return cls._feasible(candidate) and (
            not cls._feasible(old) or (
                candidate.z1 >= old.z1 and candidate.z2 <= old.z2
                and (candidate.z1 > old.z1 or candidate.z2 < old.z2)
            )
        )

    @staticmethod
    def _crowding(archive: Sequence[Evaluation]) -> list[float]:
        if len(archive) <= 2:
            return [math.inf] * len(archive)
        distances = [0.0] * len(archive)
        for objective in ("z1", "z2"):
            values = [getattr(point, objective) for point in archive]
            order = sorted(range(len(values)), key=values.__getitem__)
            first, last = order[0], order[-1]
            distances[first] = distances[last] = math.inf
            span = values[last] - values[first]
            if span:
                for before, index, after in zip(order, order[1:], order[2:]):
                    distances[index] += (values[after] - values[before]) / span
        return distances

    def _update_archive(self, archive: list[Evaluation], candidates: list[Evaluation]) -> list[Evaluation]:
        """保留非支配代表；满档时移除最拥挤的成员，尽量保留端点。"""
        unique = {}
        for point in archive + candidates:
            if self._feasible(point):
                unique.setdefault((round(point.z1, 12), round(point.z2, 12)), point)
        front = set(nondominated_points(unique.values()))
        result = [point for point in unique.values() if (point.z1, point.z2) in front]
        while len(result) > self.archive_size:
            crowding = self._crowding(result)
            result.pop(min(range(len(result)), key=crowding.__getitem__))
        return result

    @staticmethod
    def _compromise(archive: list[Evaluation]) -> Evaluation | None:
        if not archive:
            return None
        z1_ideal, z2_ideal = max(p.z1 for p in archive), min(p.z2 for p in archive)
        span1, span2 = z1_ideal - min(p.z1 for p in archive), max(p.z2 for p in archive) - z2_ideal
        return min(archive, key=lambda p: math.hypot(
            (z1_ideal - p.z1) / span1 if span1 else 0.0,
            (p.z2 - z2_ideal) / span2 if span2 else 0.0,
        ))

    def _choose_action(self, state: int, epsilon: float) -> int:
        if self.policy_rng.random() < epsilon:
            return self.policy_rng.randrange(len(self.ACTIONS))
        row = self.q_table[state]
        best = max(row)
        return self.policy_rng.choice([action for action, value in enumerate(row) if value == best])

    def _learn(self, state: int, action: int, improved: int, evaluated: int, terminal: bool) -> dict[str, Any]:
        reward = improved / evaluated
        # 下一状态仅看本代实际完成评价的粒子；20% 恰好归入高改善一档。
        next_state = 0 if not improved else 1 if 5 * improved < evaluated else 2
        old = self.q_table[state][action]
        # 学习率为 0.2，折扣因子为 0.8。终止代没有下一步收益。
        future = 0.0 if terminal else 0.8 * max(self.q_table[next_state])
        new = old + 0.2 * (reward + future - old)
        self.q_table[state][action] = new
        return dict(state=state, action=action, evaluated=evaluated, improved=improved, reward=reward,
                    next_state=next_state, terminal=terminal, q_before=old, q_after=new)

    def _move(
        self, position: Sequence[float], velocity: list[float],
        personal: Evaluation, leader: Evaluation, action: int,
    ) -> list[float]:
        w, c1, c2 = self.ACTIONS[action]
        candidate = []
        for axis, (value, (low, high), limit) in enumerate(zip(position, self.bounds, self.velocity_limits)):
            step = (w * velocity[axis]
                    + c1 * self.rng.random() * (personal.position[axis] - value)
                    + c2 * self.rng.random() * (leader.position[axis] - value))
            velocity[axis] = max(-limit, min(limit, step))
            candidate.append(max(low, min(high, value + velocity[axis])))
        return candidate

    def solve(self, time_limit: float | None = None) -> dict[str, Any]:
        """按代更新参数；达到时间上限时保留实际已评价的解。"""
        if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
            raise ValueError("时间上限必须为有限非负数。")
        started_at = time.perf_counter()
        deadline = None if time_limit is None else started_at + time_limit
        self._reset_learning()

        def expired() -> bool:
            return deadline is not None and time.perf_counter() >= deadline

        positions = [[self.rng.uniform(low, high) for low, high in self.bounds] for _ in range(self.particles)]
        velocities = [[self.rng.uniform(-limit, limit) for limit in self.velocity_limits]
                      for _ in positions]
        evaluations = []
        for position in positions:
            if expired():
                break
            evaluations.append(self._evaluate(position))
        personal = list(evaluations)
        archive = self._update_archive([], evaluations)
        state, history = 0, []
        for iteration in range(1, self.iterations + 1):
            if not evaluations or expired():
                break
            epsilon = 0.30 - 0.25 * (iteration - 1) / max(self.iterations - 1, 1)
            action = self._choose_action(state, epsilon)
            # 每代开始时确定领导者候选池，本代新解不影响同代其他粒子的领导者。
            leaders = archive or evaluations
            crowding = self._crowding(leaders)
            candidates = []
            for index, current in enumerate(evaluations):
                if expired():
                    break
                leader = leaders[0]
                if len(leaders) > 1:
                    first, second = self.rng.sample(range(len(leaders)), 2)
                    leader = leaders[first if crowding[first] >= crowding[second] else second]
                position = self._move(current.position, velocities[index], personal[index], leader, action)
                if expired():
                    break
                candidates.append(self._evaluate(position))
            if not candidates:
                break
            improved = 0
            for index, candidate in enumerate(candidates):
                old = personal[index]
                # 必须先与旧 pbest 比较，再更新个人最优，避免把改善计成平局。
                if self._improves(candidate, old):
                    improved += 1
                    personal[index] = candidate
                elif not self._improves(old, candidate) and self.rng.random() < 0.5:
                    personal[index] = candidate
            archive = self._update_archive(archive, candidates)
            terminal = iteration == self.iterations or len(candidates) < len(evaluations) or expired()
            transition = self._learn(state, action, improved, len(candidates), terminal)
            w, c1, c2 = self.ACTIONS[action]
            history.append(dict(iteration=iteration, w=w, c1=c1, c2=c2, epsilon=epsilon,
                                archive_size=len(archive), **transition))
            state, evaluations = transition["next_state"], candidates
            if terminal:
                break
        # 若在下一代首次评价前到期，把上一条实际转移改为终止转移。
        if history and not history[-1]["terminal"]:
            last = history[-1]
            state, action = last["state"], last["action"]
            self.q_table[state][action] = last["q_before"]
            last.update(self._learn(state, action, last["improved"], last["evaluated"], terminal=True))
        return dict(selected=self._compromise(archive), pareto_front=archive,
                    iterations=len(history), history=history, runtime_seconds=time.perf_counter() - started_at)


def solve_instance(
    instance_id: int, data: TerminalData, log_path: str | Path, solution_path: str | Path,
    time_limit: float | None = None, mip_gap: float | None = None, show_console: bool = True,
    seed: int | None = get_default_seed(QLMOPSO), metric_config_path: str | Path | None = None,
    data_seed: int | None = None,
) -> dict[str, Any]:
    """使用项目统一格式保存折中解、完整的最终档案与学习历史。"""
    clock = start_run()
    del mip_gap
    seed = resolve_seed("qlmopso", instance_id, seed, default_seed=get_default_seed(QLMOPSO))
    solver = QLMOPSO(data, seed=seed)
    result = solver.solve(time_limit)
    selected = result.pop("selected")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = log_path.with_name(f"{log_path.stem}_history.csv")
    with history_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=solver.HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(result["history"])
    status = "HEURISTIC_COMPLETED" if selected is not None else "NO_FEASIBLE_SOLUTION"
    log_path.write_text(
        f"method=qlmopso\nseed={seed}\niterations={result['iterations']}\nstatus={status}\n"
        f"q_table_shape=3x5\nreward=pbest_improved/evaluated\n"
        f"archive_size={len(result['pareto_front'])}\nhistory_path={history_path}\n",
        encoding="utf-8",
    )
    if show_console:
        print(f"QLMOPSO 完成：迭代 {result['iterations']} 代，档案 {len(result['pareto_front'])} 个解。")
    result.update(instance_id=instance_id, optimization_method="qlmopso", status=status, seed=seed,
                  history_path=str(history_path), objectives={
                      "z1_original_value": selected.z1 if selected is not None else None,
                      "z1_prime_value": None,
                      "z2_operating_cost": selected.z2 if selected is not None else None,
                  })
    return save_run(finish_run(result, clock), data, log_path, solution_path, metric_config_path, data_seed)
