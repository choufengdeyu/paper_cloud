"""算法无关的码头调度编码、解码与目标评价。

本模块只将候选编码转换为贪心调度并计算 Z1、Z2，不执行任何搜索，
也不维护随机数、种群、Q 表或 Pareto 档案。所有时间均以秒计。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Dict, List, Mapping, Sequence, Tuple

try:
    from .model import TerminalData, _validate_data
except ImportError:
    from model import TerminalData, _validate_data


@dataclass
class Evaluation:
    """一个候选解的编码、解码调度和双目标函数值。"""

    position: List[float]
    z1: float
    z2: float
    plan: Dict[str, Any]


class ScheduleEvaluator:
    """对单个候选编码执行确定性评价，不依赖任何优化算法。"""

    def __init__(self, data: TerminalData, *, encode_vehicles: bool = False) -> None:
        """定义基础编码范围，并按需追加车辆候选名次。"""

        _validate_data(data)
        self.data = data
        self.tasks = list(data.I1) + list(data.I2) + list(data.I3)
        self.agv_tasks, self.it_tasks = list(data.I1) + list(data.I2), list(data.I2) + list(data.I3)
        self.bays = sorted(int(bay) for bay in data.B)
        self.min_bay, self.max_bay = self.bays[0], self.bays[-1]
        self.priority_offset = 1 + len(data.I2)
        self.lower = [float(self.min_bay)] + [float(self.min_bay)] * len(data.I2) + [0.0] * len(self.tasks)
        self.upper = [float(self.max_bay - data.Gamma)] + [float(self.max_bay)] * len(data.I2) + [1.0] * len(self.tasks)
        self.vehicle_offset = len(self.lower)
        self.agv_rank_axes, self.it_rank_axes = {}, {}
        if encode_vehicles:
            for axes, tasks, fleet in (
                (self.agv_rank_axes, self.agv_tasks, data.K2),
                (self.it_rank_axes, self.it_tasks, data.K3),
            ):
                # 任务与车辆一一对应时，更换车辆编号不改变作业时刻。
                if 1 < len(fleet) < len(tasks):
                    for task in tasks:
                        axes[task] = len(self.lower)
                        self.lower.append(0.0)
                        self.upper.append(float(len(fleet) - 1))

    def _decode(self, position: Sequence[float]) -> Tuple[int, Dict[Any, int], List[Any]]:
        """四舍五入贝位编码，并以最小位置值规则得到任务处理顺序。"""

        if len(position) != len(self.lower) or not all(isfinite(value) for value in position):
            raise ValueError("候选编码的维数不匹配或含非有限数值。")
        boundary = min(max(round(position[0]), self.min_bay), self.max_bay - self.data.Gamma)
        bays: Dict[Any, int] = {}
        for task in list(self.data.I1) + list(self.data.I3):
            bays[task] = next(int(bay) for bay in self.bays if self.data.p_indirect_bay.get((task, bay), 0))
        for index, task in enumerate(self.data.I2):
            bays[task] = min(max(round(position[1 + index]), self.min_bay), self.max_bay)
        priority = {task: position[self.priority_offset + index] for index, task in enumerate(self.tasks)}
        return int(boundary), bays, sorted(self.tasks, key=lambda task: (priority[task], str(task)))

    def _release(self, task: Any) -> float:
        """返回任务所属船舶或列车的最早作业时刻。"""

        return max(
            (float(self.data.A_start[item]) for item in list(self.data.U1) + list(self.data.U2) if self.data.D.get((task, item), 0)),
            default=0.0,
        )

    def _duration(self, task: Any) -> float:
        """计算 AYC 的纵向移动和四次吊具作业持续时间。"""

        rows = abs(self.data.p_end_row.get(task, 0.0) - self.data.p_start_row.get(task, 0.0))
        return rows * self.data.d2 / (0.25 * self.data.v) + 4.0 * self.data.tau3

    def _move(self, before: Any | None, task: Any, bays: Mapping[Any, int]) -> float:
        """计算 AYC 在同一作业路径上到下一任务的移动时间。"""

        old_bay = self.data.depot_bay if before is None else bays[before]
        old_row = self.data.depot_end_row if before is None else self.data.p_end_row.get(before, 0.0)
        horizontal = abs(bays[task] - old_bay) * self.data.d1 / (0.3 * self.data.v)
        vertical = abs(old_row - self.data.p_start_row.get(task, 0.0)) * self.data.d2 / self.data.v
        return max(horizontal, vertical)

    @staticmethod
    def _vehicle(items: Sequence[Any], ready: Mapping[Any, float], used: Mapping[Any, bool]) -> Any:
        """优先让尚未使用的车辆参与任务，再选取最早可用车辆。"""

        return min(items, key=lambda item: (used[item], ready[item], str(item)))

    def _ranked_vehicle(self, items, ready, used, rank, remaining, unused):
        """按编码选车辆；余下任务数等于未用车辆数时，强制启用新车。"""
        if not rank:
            return self._vehicle(items, ready, used)
        eligible = [item for item in items if not used[item]] if remaining == unused else items
        ordered = sorted(eligible, key=lambda item: (used[item], ready[item], str(item)))
        return ordered[rank % len(ordered)]

    def evaluate(self, position: Sequence[float]) -> Evaluation:
        """解码候选解、修复安全间隔并计算目标；每次从空调度独立开始。"""

        boundary, bays, order = self._decode(position)
        aycs = list(self.data.K1)
        ayc_of = {task: aycs[0] if bays[task] <= boundary else aycs[1] for task in self.tasks}
        if len(set(ayc_of.values())) < 2:
            return Evaluation(list(position), 0.0, 1e12, {"feasible": False, "reason": "存在未使用的 AYC"})
        before, ayc_finish = {ayc: None for ayc in aycs}, {ayc: 0.0 for ayc in aycs}
        distance, count = {ayc: 0.0 for ayc in aycs}, {ayc: 0 for ayc in aycs}
        agv_ready, it_ready = ({item: 0.0 for item in self.data.K2}, {item: 0.0 for item in self.data.K3})
        agv_used, it_used = ({item: False for item in self.data.K2}, {item: False for item in self.data.K3})
        # 仅在有车辆编码的类别维护计数，以保证每辆设备都形成作业路径。
        agv_remaining, it_remaining = len(self.agv_tasks), len(self.it_tasks)
        agv_unused, it_unused = len(agv_used), len(it_used)
        agv_bay, it_bay = ({bay: 0.0 for bay in self.bays}, {bay: 0.0 for bay in self.bays})
        schedule: List[Dict[str, Any]] = []
        waits = {"ayc": 0.0, "agv": 0.0, "it": 0.0, "agv_bay": 0.0, "it_bay": 0.0}
        ship_starts, train_finishes = ({item: [] for item in self.data.U2}, {item: [] for item in self.data.U1})

        for task in order:
            bay, ayc = bays[task], ayc_of[task]
            old = before[ayc]
            arrival = max(self._release(task) if old is None else ayc_finish[ayc], 0.0) + self._move(old, task, bays)
            agv: Dict[str, Any] | None = None
            it: Dict[str, Any] | None = None
            if task in self.agv_tasks:
                axis = self.agv_rank_axes.get(task)
                if axis is None:
                    vehicle = self._vehicle(self.data.K2, agv_ready, agv_used)
                else:
                    vehicle = self._ranked_vehicle(
                        self.data.K2, agv_ready, agv_used, round(position[axis]), agv_remaining, agv_unused,
                    )
                    agv_remaining -= 1
                    agv_unused -= not agv_used[vehicle]
                ship_release = max(
                    (self.data.A_start[ship] + self.data.tau1 for ship in self.data.U2 if self.data.D.get((task, ship), 0)),
                    default=0.0,
                )
                vehicle_start = max(agv_ready[vehicle], ship_release)
                h = vehicle_start + self.data.m_agv_to_bay[bay]
                agv = {"vehicle": vehicle, "start": vehicle_start, "h": h, "o": max(h, agv_bay[bay])}
            if task in self.it_tasks:
                axis = self.it_rank_axes.get(task)
                if axis is None:
                    vehicle = self._vehicle(self.data.K3, it_ready, it_used)
                else:
                    vehicle = self._ranked_vehicle(
                        self.data.K3, it_ready, it_used, round(position[axis]), it_remaining, it_unused,
                    )
                    it_remaining -= 1
                    it_unused -= not it_used[vehicle]
                h = it_ready[vehicle] + self.data.m_it_track_to_bay[bay]
                it = {"vehicle": vehicle, "h": h, "o": max(h, it_bay[bay])}
            vehicle_ready = max([item["o"] for item in (agv, it) if item], default=0.0)
            # 式 (43) 按 AYC 实际到达时刻计算每辆车对应的 W1；Z2 累加，安全式取最大值。
            for item in (agv, it):
                if item is not None:
                    item["ayc_wait"] = max(item["o"] - arrival, 0.0)
            wait1_max = max([item["ayc_wait"] for item in (agv, it) if item], default=0.0)
            safe_ready = 0.0
            for item in schedule:
                if item["ayc"] != ayc and abs(item["bay"] - bay) <= self.data.Gamma:
                    safe_ready = max(safe_ready, item["finish"] + (self.data.Gamma + 1 - abs(item["bay"] - bay)) * self.data.d1 / (0.3 * self.data.v))
            # 式 (40) 约束的是 start-max(W1)，而不只是吊具作业开始时刻 start。
            start = max(arrival, vehicle_ready, safe_ready + wait1_max)
            finish = start + self._duration(task)
            waits["ayc"] += sum(item["ayc_wait"] for item in (agv, it) if item)
            agv_finish = 0.0
            if agv:
                agv_finish = max(agv["o"], start) + 2.0 * self.data.tau3
                agv["finish"] = agv_finish
                vehicle = agv["vehicle"]
                agv_ready[vehicle] = agv_finish + self.data.m_agv_to_bay[bay] + self.data.tau1
                agv_used[vehicle], agv_bay[bay] = True, agv_finish
                waits["agv"] += max(start - agv["o"], 0.0)
                waits["agv_bay"] += agv["o"] - agv["h"]
                for ship in self.data.U2:
                    if self.data.D.get((task, ship), 0):
                        ship_starts[ship].append(agv["start"])
            if it:
                train_release = max(
                    (self.data.A_start[train] for train in self.data.U1 if self.data.D.get((task, train), 0)),
                    default=0.0,
                )
                # 式 (36)：f_IT-tau2 >= A_start，不能仅检查首个 AYC 任务的释放时刻。
                it_start = max(it["o"], finish, agv_finish, train_release - self.data.m_it_bay_to_track[bay])
                it_finish = it_start + self.data.m_it_bay_to_track[bay] + self.data.tau2
                it["start"], it["finish"] = it_start, it_finish
                vehicle = it["vehicle"]
                # 式 (30) 的下一次 h=f_前序+m3_下一贝位；下一轮才加返回行程，不能重复加。
                it_ready[vehicle] = it_finish
                it_used[vehicle], it_bay[bay] = True, it_start
                waits["it"] += max(start - it["o"], 0.0)
                waits["it_bay"] += it["o"] - it["h"]
                for train in self.data.U1:
                    if self.data.D.get((task, train), 0):
                        train_finishes[train].append(it_finish)
            if old is not None:
                distance[ayc] += abs(bay - bays[old]) * self.data.d1
            before[ayc], ayc_finish[ayc], count[ayc] = task, finish, count[ayc] + 1
            schedule.append({"task": task, "ayc": ayc, "bay": bay, "arrival": arrival,
                             "start": start, "finish": finish, "wait1_max": wait1_max,
                             "agv": agv, "it": it})

        # 与 Gurobi 相同，所有实际时间变量必须位于调度周期内；末任务之后的返程不在此列。
        horizon = self.data.M if self.data.time_horizon is None else self.data.time_horizon
        for item in schedule:
            times = [item[key] for key in ("arrival", "start", "finish")]
            times.extend(vehicle[key] for vehicle in (item["agv"], item["it"]) if vehicle
                         for key in ("start", "finish", "h", "o"))
            if any(not isfinite(value) or value < 0 or value > horizon for value in times):
                return Evaluation(list(position), 0.0, 1e12, {"feasible": False, "reason": "时间超出调度周期"})

        x1, x2 = max(distance.values()), min(distance.values())
        x3, x4 = max(count.values()), min(count.values())
        x5, x6 = max(ayc_finish.values()), min(ayc_finish.values())
        z1 = self.data.w1 * (1.0 if x1 <= 1e-9 else x2 / x1) + self.data.w2 * x4 / x3 + self.data.w3 * x6 / x5
        train_delay = sum(max(max(times, default=0.0) - self.data.A_end[item], 0.0) for item, times in train_finishes.items())
        ship_delay = sum(max(max(times, default=0.0) - self.data.A_end[item], 0.0) for item, times in ship_starts.items())
        z2 = self.data.C1 * (
            self.data.alpha1 * waits["ayc"] + self.data.alpha2 * (waits["agv"] + waits["agv_bay"])
            + self.data.alpha3 * (waits["it"] + waits["it_bay"]) + self.data.alpha4 * sum(distance.values())
        ) + self.data.C2 * train_delay + self.data.C3 * ship_delay
        return Evaluation(list(position), z1, z2, {
            "feasible": True, "boundary": boundary, "schedule": schedule,
            "objective_1": "z1_original", "objective_2": "z2",
            "ayc_empty_distance": distance, "ayc_task_count": count, "ayc_makespan": ayc_finish,
            "waits": waits, "train_delay": train_delay, "ship_delay": ship_delay,
        })
