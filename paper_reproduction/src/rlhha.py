"""码头 RLHHA：HV/SP 强化学习、分段邻域、调度缓存和 AGV 出发修复。"""

from __future__ import annotations

from collections import OrderedDict
import csv
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Sequence, Tuple

try:
    from .model import TerminalData
    from .schedule_evaluator import Evaluation, ScheduleEvaluator
    from .result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
    from .archive_ql import ArchiveQL
except ImportError:
    from model import TerminalData
    from schedule_evaluator import Evaluation, ScheduleEvaluator
    from result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
    from archive_ql import ArchiveQL


class RLHHA:
    """基于 HV/SP 反馈的六状态、八动作 Q-learning 码头调度器。"""

    # ==================================================================
    # 高层 QL 初始化：独立随机数、六状态八动作 Q 表及学习参数。
    # ==================================================================
    def __init__(
        self, 
        data: TerminalData, 
        population_size: int = 40,
        generations: int = 100, 
        seed: int = 1, 
        cache_size: int = 4096,
    ) -> None:
        if population_size < 2 or generations < 0 or cache_size < 0:
            raise ValueError("种群至少为 2，迭代代数和缓存容量不能为负数。")
        self.population_size, self.generations = population_size, generations
        # alpha=0.2 为学习率：用多少新反馈修正已有 Q 值；此参数也用于低层编码段评分。
        # gamma=0.8 为折扣因子：控制下一状态最大 Q 值对当前更新的影响。
        # epsilon=0.5 为初始探索率：按此概率随机选算子，其余情况选当前状态 Q 值最大的算子。
        # 学习率、折扣因子和初始探索率可直接在下一行修改；它们不是状态转移概率。
        self.alpha, self.gamma, self.epsilon = 0.2, 0.8, 0.5
        self.rng = random.Random(seed)
        self.evaluator = ScheduleEvaluator(data, encode_vehicles=True)
        self.dimension = len(self.evaluator.lower)
        offset = self.evaluator.priority_offset
        vehicle_offset = self.evaluator.vehicle_offset
        it_offset = vehicle_offset + len(self.evaluator.agv_rank_axes)
        # 车辆分配按车队分段，避免互换时混用不同车队的名次范围。
        self.blocks = tuple((a, b) for a, b in (
            (0, 1), (1, offset), (offset, vehicle_offset),
            (vehicle_offset, it_offset), (it_offset, self.dimension),
        ) if b > a)
        self.direct_tasks = tuple(data.I2)
        self._task_ships = {
            task: tuple(ship for ship in data.U2 if data.D.get((task, ship), 0))
            for task in self.evaluator.agv_tasks
        }
        # 高层控制器在 archive_ql.py 中实现：Q[s,a] 为在状态 s 下执行动作 a 的价值估计。
        # Q 表有 6 行状态、8 列动作，初始 Q 值为 [0,0.01) 内的小随机数。
        # 状态 = 2 * HV 停滞档位 + SP 恶化标志；停滞档位对应 0、1~4、>=5 代。
        # 动作 a=0..7：单点交叉、两点交叉、均匀交叉、互换/优先级插入、
        # 均匀突变、翻转突变、差异位交换、部分重新初始化，具体操作见 _vary_pair。
        self.controller = ArchiveQL(self.rng)
        self._block_scores = [[0.0] * len(self.blocks) for _ in range(8)]
        self._block_uses = [[0] * len(self.blocks) for _ in range(8)]
        self._offspring_blocks: List[int] = []
        self._noop_offspring = 0
        self._effective_epsilon = self.epsilon
        self._deadline: float | None = None
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()
        self.evaluation_requests = self.cache_hits = self.cache_misses = 0

    @property
    def q_table(self):
        return self.controller.table

    def _decode_key(self, position: Sequence[float]) -> tuple:
        """以 AYC 分区、交接贝位、任务顺序和车辆名次区分解码输入。"""
        boundary, bays, order = self.evaluator._decode(position)
        ranks = tuple(round(value) for value in position[self.evaluator.vehicle_offset:])
        return boundary, tuple(bays[i] for i in self.direct_tasks), tuple(order), ranks

    @staticmethod
    def _copy_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
        """按公共评价器的计划结构复制可变字段，避免递归 deepcopy 的开销。"""

        copied = dict(plan)
        for key in ("ayc_empty_distance", "ayc_task_count", "ayc_makespan", "waits"):
            if key in plan:
                copied[key] = dict(plan[key])
        if "schedule" in plan:
            copied["schedule"] = [
                {**item, **{kind: dict(item[kind]) if item[kind] is not None else None
                           for kind in ("agv", "it")}}
                for item in plan["schedule"]
            ]
        return copied

    def _evaluate(self, position: Sequence[float]) -> Evaluation:
        """按解码方案缓存结果；命中时仍保留本次候选的原始 position。"""

        self.evaluation_requests += 1
        if self.cache_size:
            key = self._decode_key(position)
            if key in self._cache:
                self.cache_hits += 1
                self._cache.move_to_end(key)
                z1, z2, plan = self._cache[key]
                return Evaluation(list(position), z1, z2, self._copy_plan(plan))
        self.cache_misses += 1
        result = self.evaluator.evaluate(position)
        if self.cache_size:
            # 缓存和返回的计划相互隔离，外部修改 plan 不会污染后续命中结果。
            self._cache[key] = (result.z1, result.z2, self._copy_plan(result.plan))
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result

    def _evaluate_candidate(self, position: Sequence[float]) -> Evaluation:
        """延后 AGV 出发以减少等待，保持 AYC 时刻、设备路径和运输工具延误不变。"""

        result = self._evaluate(position)
        data, plan = self.evaluator.data, result.plan
        if not ArchiveQL.feasible(result) or "schedule" not in plan or data.C1 * data.alpha2 <= 0:
            return result
        schedule = plan["schedule"]
        # 已延误船舶保持原最大出发时刻；其他船舶不越过时间窗终点。
        ship_caps = {ship: data.A_end[ship] for ship in data.U2}
        for item in schedule:
            if item["agv"]:
                for ship in self._task_ships[item["task"]]:
                    ship_caps[ship] = max(ship_caps[ship], item["agv"]["start"])
        changed = False
        for item in schedule:
            vehicle = item["agv"]
            if vehicle is None:
                continue
            # o 不超过原 o 或 AYC 到达时刻，故 W1 和跨 AYC 安全间隔不增加。
            latest = max(vehicle["o"], item["arrival"]) - data.m_agv_to_bay[item["bay"]]
            latest = min([latest] + [ship_caps[ship] for ship in self._task_ships[item["task"]]])
            if latest > vehicle["start"] + 1e-9:
                vehicle["start"] = latest
                vehicle["h"] = latest + data.m_agv_to_bay[item["bay"]]
                vehicle["o"] = max(vehicle["o"], vehicle["h"])
                changed = True
        if changed:
            waits = plan["waits"]
            waits["agv"] = math.fsum(max(item["start"] - item["agv"]["o"], 0.0)
                                      for item in schedule if item["agv"])
            waits["agv_bay"] = math.fsum(item["agv"]["o"] - item["agv"]["h"]
                                          for item in schedule if item["agv"])
            cost = data.C1 * (
                data.alpha1 * waits["ayc"] + data.alpha2 * (waits["agv"] + waits["agv_bay"])
                + data.alpha3 * (waits["it"] + waits["it_bay"])
                + data.alpha4 * sum(plan["ayc_empty_distance"].values())
            ) + data.C2 * plan["train_delay"] + data.C3 * plan["ship_delay"]
            plan["departure_cost_saved"] = result.z2 - cost
            result.z2 = cost
        return result

    def _expired(self) -> bool:
        return self._deadline is not None and time.perf_counter() >= self._deadline

    def _insert_priority(self, child: List[float], block: Tuple[int, int]) -> None:
        """在实际任务顺序中插入一个任务，避免仅改变键值而不改变调度。"""

        begin, end = block
        axes = sorted(range(begin, end), key=lambda axis: (
            child[axis], str(self.evaluator.tasks[axis - self.evaluator.priority_offset])
        ))
        axis = self.rng.choice(axes)
        rank = axes.index(axis)
        destinations = [index for index in range(len(axes)) if index != rank]
        if not destinations:
            return
        axes.pop(rank)
        axes.insert(self.rng.choice(destinations), axis)
        for rank, axis in enumerate(axes, 1):
            child[axis] = rank / (len(axes) + 1)

    # ==================================================================
    # 低层启发式模块：在一个非空编码段内执行八个算子。
    # ==================================================================
    def _mutate_axis(self, child: List[float], axis: int, local: bool = False) -> None:
        """空间和车辆基因按整数变异，优先级在 [0,1] 内重采样。"""

        low, high = self.evaluator.lower[axis], self.evaluator.upper[axis]
        if not self.evaluator.priority_offset <= axis < self.evaluator.vehicle_offset:
            if local:
                value = min(max(round(child[axis]), math.ceil(low)), math.floor(high))
                neighbors = [item for item in (value - 1, value + 1) if low <= item <= high]
                child[axis] = float(self.rng.choice(neighbors) if neighbors else value)
            else:
                child[axis] = float(self.rng.randint(math.ceil(low), math.floor(high)))
        else:
            child[axis] = self.rng.uniform(low, high)

    def _vary_pair(
        self, action: int, first: Sequence[float], second: Sequence[float],
        block: Tuple[int, int],
    ) -> Tuple[List[float], List[float]]:
        """八个算子仅修改选中的一段，翻转使用包含两个端点的区间。"""

        left, right = list(first), list(second)
        begin, end = block
        size = end - begin
        if size == 1:
            if action in (0, 1, 2, 6):
                left[begin], right[begin] = right[begin], left[begin]
            else:
                for child in (left, right):
                    self._mutate_axis(child, begin, local=action not in (4, 7))
            return left, right
        if action == 0:
            # 动作 1：单点交叉，只交换当前编码段切点之后的基因。
            point = self.rng.randrange(begin + 1, end)
            left[point:end], right[point:end] = right[point:end], left[point:end]
        elif action == 1:
            # 动作 2：两点交叉，交换包含两个端点的段内区间。
            start, stop = sorted(self.rng.sample(range(begin, end), 2))
            left[start:stop + 1], right[start:stop + 1] = right[start:stop + 1], left[start:stop + 1]
        elif action == 2:
            # 动作 3：均匀交叉，按随机掩码逐基因交换父代信息。
            for axis in range(begin, end):
                if self.rng.random() < 0.5:
                    left[axis], right[axis] = right[axis], left[axis]
        elif action == 3:
            # 动作 4：优先级段按实际任务顺序插入，贝位段仍使用互换。
            for child in (left, right):
                if begin == self.evaluator.priority_offset:
                    self._insert_priority(child, block)
                else:
                    i, j = self.rng.sample(range(begin, end), 2)
                    child[i], child[j] = child[j], child[i]
        elif action == 4:
            # 动作 5：均匀突变，在所选基因的合法取值范围重采样。
            for child in (left, right):
                self._mutate_axis(child, self.rng.randrange(begin, end))
        elif action == 5:
            # 动作 6：翻转突变，反转包含左右端点的子序列。
            start, stop = sorted(self.rng.sample(range(begin, end), 2))
            for child in (left, right):
                child[start:stop + 1] = reversed(child[start:stop + 1])
        elif action == 6:
            # 动作 7：文档中的离散差分进化，即差异位交换，不是 DE/rand/1。
            differing = [i for i in range(begin, end) if left[i] != right[i]]
            if differing:
                axis = self.rng.choice(differing)
                left[axis], right[axis] = right[axis], left[axis]
        else:
            # 动作 8：对子集重新采样，引入新贝位和优先级，避免只重排已有取值。
            for child in (left, right):
                indices = self.rng.sample(range(begin, end), min(size, max(2, size // 4)))
                for axis in indices:
                    self._mutate_axis(child, axis)
        return left, right

    def _apply_action(self, action: int, population: Sequence[Evaluation]) -> Tuple[List[Evaluation], List[Evaluation]]:
        """按历史反馈选段，只重试原算子，保留真实父子关系。"""

        if action not in range(8):
            raise ValueError("动作编号必须位于 0 到 7。")
        pool = [item for item in population if ArchiveQL.feasible(item)] or list(population)
        parents, offspring = [], []
        seen = {self._decode_key(item.position) for item in population}
        self._offspring_blocks = []
        self._noop_offspring = 0
        while len(offspring) < self.population_size and not self._expired():
            first_index = self.rng.randrange(len(pool))
            others = [index for index in range(len(pool)) if index != first_index]
            second_index = self.rng.choice(others) if others else first_index
            first, second = pool[first_index], pool[second_index]
            untried = [index for index, uses in enumerate(self._block_uses[action]) if not uses]
            if untried:
                block_index = self.rng.choice(untried)
            elif self.rng.random() < self._effective_epsilon:
                block_index = self.rng.randrange(len(self.blocks))
            else:
                best = max(self._block_scores[action])
                block_index = self.rng.choice([i for i, score in enumerate(self._block_scores[action]) if score == best])
            self._block_uses[action][block_index] += 1
            block = self.blocks[block_index]
            pair = self._vary_pair(action, first.position, second.position, block)
            for index, parent in enumerate((first, second)):
                if len(offspring) >= self.population_size or self._expired():
                    break
                position = pair[index]
                key = self._decode_key(position)
                # 只用原动作与原编码段重试，不能将补救突变的贡献记给交叉。
                for _ in range(3):
                    if key not in seen or self._expired():
                        break
                    position = self._vary_pair(action, first.position, second.position, block)[index]
                    key = self._decode_key(position)
                if self._expired():
                    break
                parents.append(parent)
                if key in seen:
                    # 无效动作保留原父代作为零变化样本，不重复评价调度。
                    offspring.append(parent)
                    self._noop_offspring += 1
                else:
                    offspring.append(self._evaluate_candidate(position))
                    seen.add(key)
                self._offspring_blocks.append(block_index)
        return parents, offspring

    @staticmethod
    def _dominates(left: Evaluation, right: Evaluation) -> bool:
        return left.z1 >= right.z1 and left.z2 <= right.z2 and (
            left.z1 > right.z1 or left.z2 < right.z2
        )

    def _archive(self, items: Sequence[Evaluation]) -> List[Evaluation]:
        """目标去重后只保留可行、有限的非支配精英。"""

        feasible = [item for item in items if ArchiveQL.feasible(item)]
        unique = {}
        for item in feasible:
            unique.setdefault((item.z1, item.z2), item)
        # 两目标排序扫描，保留输入顺序以稳定相同种子的后续选择。
        kept, best_cost = set(), math.inf
        for item in sorted(unique.values(), key=lambda item: (-item.z1, item.z2)):
            if item.z2 < best_cost:
                kept.add(id(item))
                best_cost = item.z2
        return [item for item in unique.values() if id(item) in kept]

    def _refresh(self, candidates: Sequence[Evaluation]) -> List[Evaluation]:
        """按实际调度去重，再按非支配层与拥挤距离保留种群。"""

        if not candidates:
            raise ValueError("刷新种群的候选集合不能为空。")
        pool = [item for item in candidates if ArchiveQL.feasible(item)] or list(candidates)
        unique = {}
        for item in pool:
            key = self._decode_key(item.position) if len(item.position) == self.dimension else (
                tuple(item.position), item.z1, item.z2
            )
            unique.setdefault(key, item)
        pool = list(unique.values())
        return self.controller.survivors(pool, self.population_size, self._archive, self.rng)


    # ==================================================================
    # 高层控制循环：QL 选算子 -> 低层生成子代 -> HV/SP 档案反馈 -> 更新 Q 与种群。
    # ==================================================================
    def solve(self, time_limit: float | None = None) -> Dict[str, Any]:
        if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
            raise ValueError("时间上限必须为有限非负数。")
        started_at = time.perf_counter()
        self._deadline = None if time_limit is None else started_at + time_limit
        self._offspring_blocks = []
        self._noop_offspring = 0
        population = []
        for index in range(self.population_size):
            if population and self._expired():
                break
            position = []
            for axis, (low, high) in enumerate(zip(self.evaluator.lower, self.evaluator.upper)):
                if self.evaluator.priority_offset <= axis < self.evaluator.vehicle_offset:
                    position.append(self.rng.uniform(low, high))
                elif index % 2 == 0 and axis >= self.evaluator.vehicle_offset:
                    # 在引入新车辆分配的同时，保留部分原贪心解作为搜索起点。
                    position.append(0.0)
                else:
                    position.append(float(self.rng.randint(math.ceil(low), math.floor(high))))
            population.append(self._evaluate_candidate(position))
        archive = self._archive(population)
        cost_scale = self.controller.cost_scale(archive)
        # 学习环境的观测是可行 Pareto 档案的 HV/SP，固定尺度保证相邻两代可比较。
        # 这里不构造 P(s_next|s,a) 状态转移概率矩阵；随机算子和当前种群产生实际转移样本。
        previous = self.controller.metrics(archive, cost_scale)
        initial_metrics = previous
        # 初态没有已发生的停滞或 SP 恶化，从状态 0 开始。
        state, history = self.controller.neutral, []
        stagnation = 0
        for generation in range(self.generations):
            if self._expired():
                break
            # 多代运行时，探索率从 epsilon 线性降至 0.2*epsilon，逐步偏向利用已学经验。
            # 只有一代时保持初始探索率；epsilon=0 时始终不随机探索。
            self._effective_epsilon = self.epsilon * (1.0 - 0.8 * generation / max(1, self.generations - 1))
            # 高层决策：每代选择一个低层算子；该概率控制动作选择，不是状态转移概率。
            action = self.controller.choose(state, self._effective_epsilon)
            parents, offspring = self._apply_action(action, population)
            if not offspring:
                break
            if len(self._offspring_blocks) == len(offspring):
                # 每个编码段比较其父代与子代的非支配解集，尺度与主 Q 表一致。
                for block_index in set(self._offspring_blocks):
                    indices = [i for i, block in enumerate(self._offspring_blocks) if block == block_index]
                    old_front = self._archive([parents[i] for i in indices])
                    new_front = self._archive([offspring[i] for i in indices])
                    before = self.controller.metrics(old_front, cost_scale)
                    after = self.controller.metrics(new_front, cost_scale)
                    # 局部奖励只评价当前编码段的父子解集，用于段评分，不直接更新主 Q 表。
                    reward = self.controller.feedback(
                        before, after, use_spacing=min(len(old_front), len(new_front)) >= 3,
                    )["reward"]
                    self._block_scores[action][block_index] += self.alpha * (
                        reward - self._block_scores[action][block_index])
            previous_size = len(archive)
            archive = self._archive(archive + population + offspring)
            current = self.controller.metrics(archive, cost_scale)
            # 全局奖励使用有界的 HV/SP 改善幅度；不足三点时不使用 SP 奖励。
            # 控制器更新 Q(s,a) <- Q(s,a)+alpha*[r+gamma*max_a' Q(s_next,a')-Q(s,a)]。
            # transition 是本次实际观测的状态、奖励和 Q 值记录，不是概率分布。
            transition = self.controller.update(
                state, action, previous, current, self.alpha, self.gamma, stagnation=stagnation,
                use_spacing=min(previous_size, len(archive)) >= 3,
            )
            population = self._refresh(archive + population + offspring)
            history.append({
                "generation": generation + 1, **transition, "archive_size": len(archive),
                "epsilon": self._effective_epsilon, "offspring_count": len(offspring),
                "noop_offspring": self._noop_offspring,
                "unique_offspring": len({self._decode_key(item.position)
                                         if len(item.position) == self.dimension else
                                         (tuple(item.position), item.z1, item.z2) for item in offspring}),
                "evaluation_requests": self.evaluation_requests, "cache_hits": self.cache_hits,
                "schedule_evaluations": self.cache_misses,
            })
            # 先完成旧状态 s 的 Q 更新，再进入本轮观测到的新状态 s_next，供下一代选择动作。
            state, previous = transition["next_state"], current
            stagnation = transition["stagnation"]
        self._deadline = None
        best = self.controller.compromise(archive)
        return {
            "selected": archive[best] if best is not None else None,
            "initial_metrics": initial_metrics, "final_metrics": previous,
            "learning_cost_scale": cost_scale, "pareto_front": archive, "history": history,
            "generations": len(history), "runtime_seconds": time.perf_counter() - started_at,
            "cache_stats": {
                "evaluation_requests": self.evaluation_requests, "cache_hits": self.cache_hits,
                "schedule_evaluations": self.cache_misses, "cache_entries": len(self._cache),
                "cache_capacity": self.cache_size,
                "hit_rate": self.cache_hits / max(1, self.evaluation_requests),
            },
        }


def solve_instance(
    instance_id: int, data: TerminalData, log_path: str | Path, solution_path: str | Path,
    time_limit: float | None = None, mip_gap: float | None = None, show_console: bool = True,
    seed: int | None = get_default_seed(RLHHA), metric_config_path: str | Path | None = None, data_seed: int | None = None,
) -> Dict[str, Any]:
    """运行唯一的 RLHHA 实现，按 rlhha 保存调度、学习历史和最终指标。"""

    run_clock = start_run()
    del mip_gap
    log_path, solution_path = Path(log_path), Path(solution_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    # 不改变构造函数当前的代数设置；最终指标不参与内部 Q-learning 奖励。
    # 命令行/Python 显式参数优先；未指定时沿用算法定义中的默认种子。
    seed = resolve_seed("rlhha", instance_id, seed, default_seed=get_default_seed(RLHHA))
    outcome = RLHHA(data, seed=seed).solve(time_limit)
    selected = outcome["selected"]
    feasible = selected is not None
    z1, z2 = (selected.z1, selected.z2) if feasible else (None, None)
    history_path = log_path.with_name(f"{log_path.stem}_history.csv")
    history = outcome["history"]
    with history_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "generation", "state", "action", "next_state", *ArchiveQL.fields, "archive_size",
            "q_before", "q_after", "epsilon", "offspring_count", "noop_offspring", "unique_offspring",
            "evaluation_requests", "cache_hits", "schedule_evaluations",
        ))
        writer.writeheader()
        writer.writerows(history)
    status = "HEURISTIC_COMPLETED" if feasible else "NO_FEASIBLE_SOLUTION"
    log_lines = [
        "method=rlhha", "learning_feedback=HV_SP", f"q_table_shape={ArchiveQL.state_count}x8",
        "state_signal=hv_stagnation_bucket,sp_deterioration", "reward=hv_reward+0.2*sp_reward",
        "vehicle_assignment=ranked_agv_it", "operator_retry=same_action_and_block",
        "parent_selection=uniform_feasible", "population_selection=Pareto_then_crowding",
        "population_diversity=decoded_dedup_extremes_crowding", "priority_neighbor=task_insertion",
        "block_selection=HV_SP_feedback", "exploration=epsilon_to_0.2epsilon",
        "departure_refinement=deadline_capped_AGV_dispatch",
        f"initial_hv={outcome['initial_metrics'][0]}\ninitial_sp={outcome['initial_metrics'][1]}\nfinal_hv={outcome['final_metrics'][0]}\nfinal_sp={outcome['final_metrics'][1]}\nlearning_cost_scale={outcome['learning_cost_scale']}",
        f"history_path={history_path}", f"status={status}", f"generations={outcome['generations']}",
        f"pareto_front_size={len(outcome['pareto_front'])}", f"z1={z1}", f"z2={z2}",
    ] + [f"{key}={value}" for key, value in outcome["cache_stats"].items()]
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    if show_console:
        print(f"RLHHA 完成：迭代 {outcome['generations']} 代，缓存命中率 {outcome['cache_stats']['hit_rate']:.1%}。")
    result = {
        "instance_id": instance_id, "optimization_method": "rlhha", "status": status,
        "seed": seed, "pareto_front": outcome["pareto_front"],
        "history": history, "history_path": str(history_path),
        "runtime_seconds": outcome["runtime_seconds"], "pareto_front_size": len(outcome["pareto_front"]),
        "cache_stats": outcome["cache_stats"],
        "objectives": {"z1_original_value": z1, "z1_prime_value": None, "z2_operating_cost": z2},
    }
    return save_run(finish_run(result, run_clock), data, log_path, solution_path, metric_config_path, data_seed)
