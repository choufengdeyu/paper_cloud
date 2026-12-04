"""
U 型自动化海铁联运集装箱码头多设备调度模型。

本文件负责读取 JSON 算例并使用 Gurobi 构建数学模型。求解器参数覆盖、
日志记录和结果保存由 `exact_solver.py` 负责。

原论文包含分式目标函数以及若干 max/min/abs 表达式。为了让模型能够直接
通过 gurobipy 求解，本实现保留论文的主要决策结构，使用 Gurobi 的广义约束
处理绝对值；公共调度结构分别用于原始 Z1 非凸模型和 Z1'/Z2 线性模型，
精确求解入口分别求解 Z1、Z1'、Z2，三个比值二次等式仅存在于原始 Z1 模型。
启发式评价使用原始分式 Z1，不使用近似 Z1'。
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from math import isfinite
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Hashable, List, Mapping, Sequence, Tuple

import gurobipy as gp
from gurobipy import GRB


Task = Hashable
Equipment = Hashable
Bay = int
Transport = Hashable

DEPOT = "__depot__"

# 数据加载和模型构建使用同一套参数定义。


@dataclass
class TerminalData:
    """保存优化模型所需的集合与参数。"""

    # 任务集合：
    # I1 = 间接换装卸船任务
    # I2 = 直接换装任务
    # I3 = 间接换装装车任务
    I1: Sequence[Task]
    I2: Sequence[Task]
    I3: Sequence[Task]

    # 贝位/交接点集合与设备集合。
    B: Sequence[Bay]
    K1: Sequence[Equipment]  # AYC 集合；论文假设共有两台 AYC。
    K2: Sequence[Equipment]  # AGV 集合
    K3: Sequence[Equipment]  # IT 集合

    # 运输工具集合。
    U1: Sequence[Transport]  # 列车集合
    U2: Sequence[Transport]  # 船舶集合

    # D[i, u] = 1 表示任务 i 属于运输工具 u，否则为 0。
    D: Mapping[Tuple[Task, Transport], int] = field(default_factory=dict)

    # p_indirect_bay[i, b] = 1 表示间接换装任务 i 的固定交接贝位为 b。
    # 直接换装任务的交接贝位由决策变量 delta[i, b] 选择。
    p_indirect_bay: Mapping[Tuple[Task, Bay], int] = field(default_factory=dict)

    # p_start_row[i] 与 p_end_row[i] 分别表示任务 i 的起始行与结束行。
    p_start_row: Mapping[Task, float] = field(default_factory=dict)
    p_end_row: Mapping[Task, float] = field(default_factory=dict)

    # 船舶/列车运输工具 u 的作业时间窗 [A_start[u], A_end[u]]。
    A_start: Mapping[Transport, float] = field(default_factory=dict)
    A_end: Mapping[Transport, float] = field(default_factory=dict)

    # 车辆到不同贝位的运输时间参数。
    m_agv_to_bay: Mapping[Bay, float] = field(default_factory=dict)
    m_it_bay_to_track: Mapping[Bay, float] = field(default_factory=dict)
    m_it_track_to_bay: Mapping[Bay, float] = field(default_factory=dict)

    # 作业时间参数。
    tau1: float = 1.0  # AQC 单位作业时间
    tau2: float = 1.0  # GC 单位作业时间
    tau3: float = 1.0  # AYC 吊具单位作业时间

    # 场地布局与设备移动参数。
    Gamma: int = 2
    M: float = 10_000.0  # 旧数据的调度时间上界（秒），不再作为统一大 M 系数。
    time_horizon: float | None = None  # 显式调度周期（秒）；未提供时沿用 M。
    d1: float = 1.0  # 单位贝位长度
    d2: float = 1.0  # 行间距
    v: float = 1.0  # AYC 大车空载移动速度
    agv_speed: float = 1.0  # AGV 平均移动速度
    it_speed: float = 1.0  # IT 平均移动速度
    depot_bay: Bay = 1
    depot_start_row: float = 1.0
    depot_end_row: float = 1.0

    # 成本参数。
    alpha1: float = 1.0  # AYC 单位等待时间能耗系数
    alpha2: float = 1.0  # AGV 单位等待时间能耗系数
    alpha3: float = 1.0  # IT 单位等待时间能耗系数
    alpha4: float = 1.0  # AYC 单位空驶距离能耗系数
    C1: float = 1.0
    C2: float = 1.0
    C3: float = 1.0

    # AYC 工作负载均衡目标中的权重。
    w1: float = 1.0 / 3.0
    w2: float = 1.0 / 3.0
    w3: float = 1.0 / 3.0

    # 可选的“”“”求解器“”“”“控制参数。
    time_limit: float | None = None
    mip_gap: float | None = None


def _unique(items: Sequence[Hashable]) -> List[Hashable]:
    """按原始顺序返回元素，同时检查是否存在重复编号。"""

    seen: set[Hashable] = set()
    result: List[Hashable] = []
    for item in items:
        if item in seen:
            raise ValueError(f"发现重复编号：{item!r}")
        seen.add(item)
        result.append(item)
    return result


def _param(mapping: Mapping[Any, float], key: Any, default: float = 0.0) -> float:
    """读取数值参数；若缺失则返回默认值。"""

    return float(mapping.get(key, default))


def _validate_data(data: TerminalData) -> None:
    """在构建变量前检查模型所需的基本假设。"""

    if len(data.K1) != 2:
        raise ValueError("论文模型假设 K1 中恰好有两台 AYC。")
    if not data.B:
        raise ValueError("贝位集合 B 不能为空。")
    if sorted(data.B) != list(range(1, len(data.B) + 1)):
        raise ValueError("论文要求贝位集合 B 为从 1 开始的连续整数。")

    all_tasks = list(data.I1) + list(data.I2) + list(data.I3)
    _unique(all_tasks)
    if DEPOT in all_tasks:
        raise ValueError("任务编号不能使用保留的虚拟节点编号。")

    all_equipment = list(data.K1) + list(data.K2) + list(data.K3)
    _unique(all_equipment)
    if (data.I1 or data.I2) and not data.K2:
        raise ValueError("存在卸船或直接换装任务时必须提供 AGV。")
    if (data.I2 or data.I3) and not data.K3:
        raise ValueError("存在直接换装或装车任务时必须提供 IT。")

    if len(all_tasks) < len(data.K1):
        raise ValueError("任务数少于 AYC 数量，无法满足每台 AYC 均形成作业路径的要求。")
    if len(data.I1) + len(data.I2) < len(data.K2):
        raise ValueError("AGV 任务数少于 AGV 数量，无法满足每台 AGV 均形成作业路径的要求。")
    if len(data.I2) + len(data.I3) < len(data.K3):
        raise ValueError("IT 任务数少于 IT 数量，无法满足每台 IT 均形成作业路径的要求。")

    for task in list(data.I1) + list(data.I3):
        total = sum(int(data.p_indirect_bay.get((task, b), 0)) for b in data.B)
        if total != 1:
            raise ValueError(
                f"间接换装任务 {task!r} 必须在 p_indirect_bay 中指定且仅指定一个固定贝位。"
            )

    if data.v <= 0:
        raise ValueError("AYC 速度 v 必须为正数。")
    if data.agv_speed <= 0:
        raise ValueError("AGV 速度必须为正数。")
    if data.it_speed <= 0:
        raise ValueError("IT 速度必须为正数。")
    if data.M <= 0:
        raise ValueError("兼容时间上界 M 必须为正数。")
    if not isfinite(data.d1) or data.d1 <= 0:
        raise ValueError("单位贝位长度 d1 必须为有限正数。")
    horizon = data.M if data.time_horizon is None else data.time_horizon
    if not isfinite(horizon) or horizon <= 0:
        raise ValueError("调度时间上界必须是有限正数，单位为秒。")
    if int(data.Gamma) != data.Gamma or data.Gamma < 0 or max(data.B) - data.Gamma < min(data.B):
        raise ValueError("安全距离 Gamma 与贝位范围不匹配。")
    if abs(data.w1 + data.w2 + data.w3 - 1.0) > 1e-9:
        raise ValueError("Z1 的三个权重之和必须等于 1。")
    if any(not isfinite(value) or value < 0 for value in (data.w1, data.w2, data.w3)):
        raise ValueError("Z1 的权重必须为有限非负数。")

    # 附录中的车辆侧任务数公式：|I'| = (|I1| + |I2|) + (|I2| + |I3|)。
    # 直接换装任务同时需要 AGV 和 IT 运输，因此在两类车辆任务集中各计一次。
    total_vehicle_tasks = (len(data.I1) + len(data.I2)) + (len(data.I2) + len(data.I3))
    if total_vehicle_tasks < len(all_tasks):
        raise ValueError("车辆侧任务数必须不少于总任务数。")


def data_loader(instance_path: str | Path) -> TerminalData:
    """读取紧凑的 JSON 实例，并生成数学模型需要的完整参数。

    JSON 文件保存论文实验表中的规模和随机种子。其他参数由固定规则补齐，
    因此同一实例每次读取都完全一致，且不会改变全局随机状态。
    """

    path = Path(instance_path)
    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    required = {
        "instance_id", "task_counts", "vehicle_task_count",
        "equipment_counts", "transport_counts", "seed",
    }
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"实例文件 {path} 缺少字段：{sorted(missing)}")
    return _generate_terminal_data(raw)


def _generate_tasks(raw: Mapping[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    """校验任务规模，并按类别生成稳定的任务编号。"""

    counts = raw["task_counts"]
    n_i1, n_i2, n_i3 = (int(counts[key]) for key in ("I1", "I2", "I3"))
    if n_i1 + n_i2 + n_i3 != int(counts["total"]):
        raise ValueError(f"实例 {raw['instance_id']} 的任务总数与 I1/I2/I3 之和不一致。")
    if n_i1 + 2 * n_i2 + n_i3 != int(raw["vehicle_task_count"]):
        raise ValueError(f"实例 {raw['instance_id']} 的车辆侧任务数不符合计算公式。")
    I1 = [f"U{i:03d}" for i in range(1, n_i1 + 1)]
    I2 = [f"D{i:03d}" for i in range(1, n_i2 + 1)]
    I3 = [f"L{i:03d}" for i in range(1, n_i3 + 1)]
    return I1, I2, I3


def _generate_terminal_data(raw: Mapping[str, Any]) -> TerminalData:
    """根据实例规模和种子生成完整的集合及参数。"""

    I1, I2, I3 = _generate_tasks(raw)
    tasks = I1 + I2 + I3
    bays = list(range(1, 28))
    rng = random.Random(int(raw["seed"]))

    # 间接换装任务的贝位固定，直接换装任务的贝位由模型决定。
    p_indirect_bay = {(task, rng.choice(bays)): 1 for task in I1 + I3}
    p_start_row = {task: float(rng.randint(2, 11)) for task in I1}
    p_start_row.update({task: 1.0 for task in I2})
    p_start_row.update({task: 12.0 for task in I3})
    p_end_row = {task: 12.0 for task in I1 + I2}
    p_end_row.update({task: float(rng.randint(2, 11)) for task in I3})

    equipment = raw["equipment_counts"]
    transports = raw["transport_counts"]
    ships = [f"S{i}" for i in range(1, int(transports["ships"]) + 1)]
    trains = [f"T{i}" for i in range(1, int(transports["trains"]) + 1)]
    if not ships or not trains:
        raise ValueError("当前模型要求每个实例至少包含一艘船和一列列车。")

    # I1 属于船舶，I3 属于列车，I2 同时连接一艘船和一列列车。
    D: Dict[Tuple[Task, Transport], int] = {}
    for index, task in enumerate(I1):
        D[task, ships[index % len(ships)]] = 1
    for index, task in enumerate(I2):
        D[task, ships[index % len(ships)]] = 1
        D[task, trains[index % len(trains)]] = 1
    for index, task in enumerate(I3):
        D[task, trains[index % len(trains)]] = 1

    bay_length = 13.0
    ayc_speed, agv_speed, it_speed = 2.0, 6.0, 8.0
    agv_times, it_to_track, it_from_track = make_appendix_travel_times(
        bays, bay_length, agv_speed, it_speed
    )
    horizon = max(7_200.0, len(tasks) * 600.0)

    return TerminalData(
        I1=I1, I2=I2, I3=I3, B=bays,
        K1=["AYC1", "AYC2"],
        K2=[f"AGV{i}" for i in range(1, int(equipment["agv"]) + 1)],
        K3=[f"IT{i}" for i in range(1, int(equipment["it"]) + 1)],
        U1=trains, U2=ships, D=D,
        p_indirect_bay=p_indirect_bay,
        p_start_row=p_start_row, p_end_row=p_end_row,
        A_start={transport: 0.0 for transport in ships + trains},
        A_end={transport: horizon for transport in ships + trains},
        m_agv_to_bay=agv_times,
        m_it_bay_to_track=it_to_track,
        m_it_track_to_bay=it_from_track,
        Gamma=3, M=1_000_000, time_horizon=raw.get("time_horizon"),
        d1=bay_length, d2=2.6,
        v=ayc_speed, agv_speed=agv_speed, it_speed=it_speed,
        tau1=140, tau2=120, tau3=100,
        alpha1=0.0138, alpha2=0.0065, alpha3=0.0111, alpha4=0.0206,
        C1=0.12, C2=0.20, C3=0.23,
        w1=0.4, w2=0.3, w3=0.3,
        depot_bay=1, depot_start_row=1, depot_end_row=1,

        time_limit=3600, 
        mip_gap=0.01,
    )


def build_model(
    data: TerminalData,
    include_original_z1: bool = True,
) -> Tuple[gp.Model, Dict[str, Any]]:
    """
    构建混合整数优化模型。

    当 include_original_z1 为 True 时，模型额外创建原始 Z1 的三个
    双线性比值约束，因此属于非凸 MIQCP；为 False 时仅保留 Z1' 与
    Z2 所需的线性结构，可用于第二、三阶段求解。

    返回
    -------
    model:
        gurobipy.Model 对象；调用 model.optimize() 即可求解。
    var:
        重要决策变量字典；所有时间变量均以秒计，目标值无需单位换算。
    """

    _validate_data(data)

    # 输入数据与内部时间变量统一使用秒，保留原始速度和单位时间成本系数。
    time_horizon = data.M if data.time_horizon is None else data.time_horizon

    I1 = list(data.I1)
    I2 = list(data.I2)
    I3 = list(data.I3)
    I = I1 + I2 + I3
    B = sorted(int(b) for b in data.B)
    K1 = list(data.K1)
    K2 = list(data.K2)
    K3 = list(data.K3)
    K = K1 + K2 + K3
    U1 = list(data.U1)
    U2 = list(data.U2)

    min_bay = min(B)
    max_bay = max(B)
    bay_span = max_bay - min_bay
    max_empty_distance = bay_span * data.d1

    agv_tasks = I1 + I2
    it_tasks = I2 + I3

    eligible_tasks: Dict[Equipment, List[Task]] = {}
    for k in K1:
        eligible_tasks[k] = I
    for k in K2:
        eligible_tasks[k] = agv_tasks
    for k in K3:
        eligible_tasks[k] = it_tasks

    def row_start(task: Task | str) -> float:
        return data.depot_start_row if task == DEPOT else _param(data.p_start_row, task)

    def row_end(task: Task | str) -> float:
        return data.depot_end_row if task == DEPOT else _param(data.p_end_row, task)

    def ayc_vertical_duration(task: Task) -> float:
        """计算 AYC 对单个任务进行载荷小车移动和吊具作业所需的时间。"""

        row_distance = abs(_param(data.p_end_row, task) - _param(data.p_start_row, task))
        return row_distance * data.d2 / (0.25 * data.v) + 4.0 * data.tau3

    model = gp.Model("u_shaped_sric_terminal")
    model.ModelSense = GRB.MINIMIZE

    if data.time_limit is not None:
        model.Params.TimeLimit = data.time_limit
    if data.mip_gap is not None:
        model.Params.MIPGap = data.mip_gap

    # ------------------------------------------------------------------
    # 论文中的主要决策变量。
    # ------------------------------------------------------------------

    # x：AYC 1 作业区域的右边界。
    x = model.addVar(lb=min_bay, ub=max_bay - data.Gamma, vtype=GRB.INTEGER, name="x")

    # delta[i,b]：直接换装任务 i 是否选择贝位 b 作为交接点。
    delta = model.addVars(I2, B, vtype=GRB.BINARY, name="delta")

    # psi[i,b]：任务 i 的实际交接贝位；间接任务固定，直接任务由模型选择。
    psi = model.addVars(I, B, vtype=GRB.BINARY, name="psi")

    # Y[i,k]：任务 i 是否由 AYC k 作业。
    Y = model.addVars(I, K1, vtype=GRB.BINARY, name="Y")

    # z[i,k]：任务 i 是否由 AGV/IT 车辆 k 运输。
    z_keys = [(i, k) for k in K2 for i in agv_tasks] + [(i, k) for k in K3 for i in it_tasks]
    z = model.addVars(z_keys, vtype=GRB.BINARY, name="z")

    # y[i,j,k]：在设备 k 的作业序列中，任务/节点 i 是否紧邻任务/节点 j 之前。
    y_keys = []
    for k in K:
        nodes = [DEPOT] + eligible_tasks[k]
        y_keys.extend((i, j, k) for i in nodes for j in nodes if i != j)
    y = model.addVars(y_keys, vtype=GRB.BINARY, name="y")

    # 设备开始、完成、到达等时间变量。
    skeys = [(i, k) for k in K for i in eligible_tasks[k]]
    s = model.addVars(skeys, lb=0.0, ub=time_horizon, name="s")
    f = model.addVars(skeys, lb=0.0, ub=time_horizon, name="f")

    vehicle_tasks = agv_tasks + it_tasks
    h_keys = [(i, k) for k in K2 for i in agv_tasks] + [(i, k) for k in K3 for i in it_tasks]
    h = model.addVars(h_keys, lb=0.0, ub=time_horizon, name="h")
    o = model.addVars(h_keys, lb=0.0, ub=time_horizon, name="o")

    # E[i,j,k]：AYC k 在连续任务/节点 i 到 j 之间的空驶距离。
    ayc_arc_keys = [(i, j, k) for (i, j, k) in y_keys if k in K1]
    E = model.addVars(ayc_arc_keys, lb=0.0, ub=max_empty_distance, name="E")

    # 等待时间变量。
    W1_keys = [
        (i, kayc, kv)
        for i in I
        for kayc in K1
        for kv in K2 + K3
        if (i, kv) in z
    ]
    W1 = model.addVars(W1_keys, lb=0.0, ub=time_horizon, name="W1_ayc_waits_vehicle")

    W2_keys = [
        (i, kv, kayc)
        for i in I
        for kv in K2 + K3
        for kayc in K1
        if (i, kv) in z
    ]
    W2 = model.addVars(W2_keys, lb=0.0, ub=time_horizon, name="W2_vehicle_waits_ayc")

    # AYC 到达任务交接点的时刻，以及公式 (22) 中两类车辆等待时间的最大值。
    ayc_arrival = model.addVars(I, K1, lb=0.0, ub=time_horizon, name="ayc_arrival")
    wait1_agv = model.addVars(I, K1, lb=0.0, ub=time_horizon, name="wait1_agv_sum")
    wait1_it = model.addVars(I, K1, lb=0.0, ub=time_horizon, name="wait1_it_sum")
    wait1max = model.addVars(I, K1, lb=0.0, ub=time_horizon, name="wait_after_ayc_task")

    # 车辆因交接点被同类车辆占用而产生的等待时间，等于 o-h。
    vehicle_bay_wait = model.addVars(h_keys, lb=0.0, ub=time_horizon, name="vehicle_bay_wait")

    # AYC 两两任务之间的安全作业先后顺序变量。
    theta = model.addVars(list(combinations(I, 2)), vtype=GRB.BINARY, name="theta_safety_order")

    # 路径启用变量和顺序变量，用于形成设备路径并消除子回路。
    route_used = model.addVars(K, lb=1.0, ub=1.0, vtype=GRB.BINARY, name="route_used")
    order = model.addVars(skeys, lb=0.0, ub=len(I) + 1, name="order")

    # 延误惩罚目标中使用的延误时间变量。
    train_delay = model.addVars(
        U1, lb=0.0, ub={u: max(0.0, time_horizon - _param(data.A_end, u)) for u in U1},
        name="train_delay",
    )
    ship_delay = model.addVars(
        U2, lb=0.0, ub={u: max(0.0, time_horizon - _param(data.A_end, u)) for u in U2},
        name="ship_delay",
    )

    # ------------------------------------------------------------------
    # 公式 (3)-(7)：AYC 作业区域边界与交接点分配。
    # ------------------------------------------------------------------

    # 公式 (4)：每个直接换装任务只能选择一个交接点。
    for i in I2:
        model.addConstr(gp.quicksum(delta[i, b] for b in B) == 1, name=f"direct_one_bay[{i}]")

    # 公式 (5)：直接任务使用 delta，间接任务使用已知固定贝位。
    for i in I:
        for b in B:
            if i in I2:
                model.addConstr(psi[i, b] == delta[i, b], name=f"psi_direct[{i},{b}]")
            else:
                fixed = int(data.p_indirect_bay.get((i, b), 0))
                model.addConstr(psi[i, b] == fixed, name=f"psi_fixed[{i},{b}]")

    # 每个任务的交接点位置，后续多个约束都会调用。
    bay_pos = model.addVars(I, lb=min_bay, ub=max_bay, name="bay_pos")
    for i in I:
        model.addConstr(
            bay_pos[i] == gp.quicksum(b * psi[i, b] for b in B),
            name=f"bay_position[{i}]",
        )

    # 每个任务恰好分配给两台 AYC 中的一台。
    for i in I:
        model.addConstr(gp.quicksum(Y[i, k] for k in K1) == 1, name=f"one_ayc[{i}]")

        # 公式 (6)-(7) 的线性化形式：AYC 1 负责 bay <= x，AYC 2 负责 bay >= x+1。
        model.addConstr(bay_pos[i] <= x + bay_span * (1 - Y[i, K1[0]]), name=f"ayc1_area[{i}]")
        model.addConstr(bay_pos[i] >= x + 1 - (bay_span + 1 - data.Gamma) * (1 - Y[i, K1[1]]), name=f"ayc2_area[{i}]")

    # ------------------------------------------------------------------
    # 公式 (8)-(19)：设备分配、路径构造与作业排序。
    # ------------------------------------------------------------------

    for i in agv_tasks:
        model.addConstr(gp.quicksum(z[i, k] for k in K2) == 1, name=f"one_agv[{i}]")

    for i in it_tasks:
        model.addConstr(gp.quicksum(z[i, k] for k in K3) == 1, name=f"one_it[{i}]")

    def allocation_expr(task: Task, k: Equipment) -> gp.Var:
        """返回任务与设备组合对应的分配变量。"""

        if k in K1:
            return Y[task, k]
        return z[task, k]

    for k in K:
        tasks = eligible_tasks[k]
        nodes = [DEPOT] + tasks
        n_tasks = max(1, len(tasks))

        # 只要某台设备被分配了任务，就启用该设备路径。
        for i in tasks:
            model.addConstr(route_used[k] >= allocation_expr(i, k), name=f"route_if_assigned[{i},{k}]")
        model.addConstr(
            route_used[k] <= gp.quicksum(allocation_expr(i, k) for i in tasks),
            name=f"route_only_if_task[{k}]",
        )

        # 若设备路径被启用，则从虚拟起点出发一次，并最终回到虚拟终点一次。
        model.addConstr(gp.quicksum(y[DEPOT, j, k] for j in tasks) == route_used[k], name=f"depot_out[{k}]")
        model.addConstr(gp.quicksum(y[i, DEPOT, k] for i in tasks) == route_used[k], name=f"depot_in[{k}]")

        # 流守恒：被分配的任务恰好有一个前序节点和一个后继节点。
        for i in tasks:
            model.addConstr(
                gp.quicksum(y[i, j, k] for j in nodes if j != i) == allocation_expr(i, k),
                name=f"task_out[{i},{k}]",
            )
            model.addConstr(
                gp.quicksum(y[j, i, k] for j in nodes if j != i) == allocation_expr(i, k),
                name=f"task_in[{i},{k}]",
            )
            model.addConstr(order[i, k] <= n_tasks * allocation_expr(i, k), name=f"order_active[{i},{k}]")

        # 将路径弧变量与弧两端任务的分配变量关联。
        for i in nodes:
            for j in nodes:
                if i == j:
                    continue
                if i != DEPOT:
                    model.addConstr(y[i, j, k] <= allocation_expr(i, k), name=f"arc_from_alloc[{i},{j},{k}]")
                if j != DEPOT:
                    model.addConstr(y[i, j, k] <= allocation_expr(j, k), name=f"arc_to_alloc[{i},{j},{k}]")

        # 使用 MTZ 约束消除任务到任务路径中的子回路。
        for i in tasks:
            for j in tasks:
                if i == j:
                    continue
                model.addConstr(
                    order[j, k] >= order[i, k] + 1 - n_tasks * (1 - y[i, j, k]),
                    name=f"mtz[{i},{j},{k}]",
                )

    # ------------------------------------------------------------------
    # 公式 (20)：直接任务可以选择任意贝位。
    # 该条件已由 delta 的二进制属性和 sum_b delta[i,b] = 1 保证。
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 公式 (21)-(34)：作业时间关系与多设备时间耦合。
    # ------------------------------------------------------------------

    # 为每条 AYC 路径弧构造贝位移动距离和“水平/纵向移动时间最大值”。
    ayc_move_time: Dict[Tuple[Task | str, Task | str, Equipment], gp.Var] = {}
    bay_bounds = {
        i: (min_bay, max_bay) if i in I2 else next(
            (b, b) for b in B if data.p_indirect_bay.get((i, b), 0)
        )
        for i in I
    }
    bay_bounds[DEPOT] = (data.depot_bay, data.depot_bay)
    for i, j, k in ayc_arc_keys:
        diff_lb = bay_bounds[j][0] - bay_bounds[i][1]
        diff_ub = bay_bounds[j][1] - bay_bounds[i][0]
        distance_ub = max(abs(diff_lb), abs(diff_ub)) * data.d1
        cart_time_ub = distance_ub / (0.3 * data.v)
        row_move_time = abs(row_end(i) - row_start(j)) * data.d2 / data.v
        E[i, j, k].UB = distance_ub
        diff = model.addVar(lb=diff_lb, ub=diff_ub, name=f"bay_diff[{i},{j},{k}]")
        dist = model.addVar(lb=0.0, ub=distance_ub / data.d1, name=f"bay_absdiff[{i},{j},{k}]")
        cart_time = model.addVar(lb=0.0, ub=cart_time_ub, name=f"ayc_cart_time[{i},{j},{k}]")
        ayc_move_time[i, j, k] = model.addVar(
            lb=0.0,
            ub=max(cart_time_ub, row_move_time),
            name=f"ayc_move_time[{i},{j},{k}]",
        )
        pos_i = data.depot_bay if i == DEPOT else bay_pos[i]
        pos_j = data.depot_bay if j == DEPOT else bay_pos[j]
        model.addConstr(diff == pos_j - pos_i, name=f"bay_diff_def[{i},{j},{k}]")
        model.addGenConstrAbs(dist, diff, name=f"bay_abs_def[{i},{j},{k}]")
        # E = 实际距离 × 弧选择变量；线性化只需该弧的最大可能距离。
        model.addConstr(E[i, j, k] >= data.d1 * dist - distance_ub * (1 - y[i, j, k]), name=f"E_lb[{i},{j},{k}]")
        model.addConstr(E[i, j, k] <= data.d1 * dist, name=f"E_ub[{i},{j},{k}]")
        model.addConstr(E[i, j, k] <= distance_ub * y[i, j, k], name=f"E_active[{i},{j},{k}]")
        model.addConstr(
            cart_time == E[i, j, k] / (0.3 * data.v),
            name=f"ayc_cart_time_def[{i},{j},{k}]",
        )
        model.addGenConstrMax(
            ayc_move_time[i, j, k],
            [cart_time],
            constant=row_move_time,
            name=f"ayc_move_time_def[{i},{j},{k}]",
        )

    # 公式 (21)：AYC 作业完成时间。
    for i in I:
        dur = ayc_vertical_duration(i)
        for k in K1:
            model.addGenConstrIndicator(Y[i, k], True, f[i, k] >= s[i, k] + dur, name=f"ayc_finish[{i},{k}]")
            model.addGenConstrIndicator(Y[i, k], False, s[i, k] == 0.0, name=f"ayc_s_active[{i},{k}]")
            model.addGenConstrIndicator(Y[i, k], False, f[i, k] == 0.0, name=f"ayc_f_active[{i},{k}]")

    # 公式 (22)、(37)：精确定义 AYC 到达下一任务交接点的时刻。
    # 首任务从关联船舶/列车时间窗起点出发，后续任务从前序任务完成时刻出发。
    task_release = {
        i: max(
            (
                _param(data.A_start, u)
                for u in U1 + U2
                if int(data.D.get((i, u), 0)) == 1
            ),
            default=0.0,
        )
        for i in I
    }
    for i, j, k in ayc_arc_keys:
        if j == DEPOT:
            continue
        departure_time = task_release[j] if i == DEPOT else f[i, k]
        ready_time = departure_time + ayc_move_time[i, j, k]
        model.addGenConstrIndicator(
            y[i, j, k], True, ayc_arrival[j, k] == ready_time,
            name=f"ayc_arrival_def[{i},{j},{k}]",
        )

    for i in I:
        for k in K1:
            model.addGenConstrIndicator(
                Y[i, k], False, ayc_arrival[i, k] == 0.0,
                name=f"ayc_arrival_active[{i},{k}]",
            )
            model.addGenConstrIndicator(
                Y[i, k], True, s[i, k] >= ayc_arrival[i, k] + wait1max[i, k],
                name=f"ayc_start_after_arrival[{i},{k}]",
            )

    # 公式 (23)-(26)：AGV 作业时间关系。
    for i in agv_tasks:
        agv_travel_to_bay = gp.quicksum(_param(data.m_agv_to_bay, b) * psi[i, b] for b in B)
        for k in K2:
            model.addGenConstrIndicator(z[i, k], True, h[i, k] == s[i, k] + agv_travel_to_bay, name=f"agv_arrive[{i},{k}]")
            model.addConstr(o[i, k] >= h[i, k], name=f"agv_idle_after_occupied[{i},{k}]")
            model.addGenConstrIndicator(
                z[i, k], True,
                f[i, k] >= o[i, k] + gp.quicksum(W2[i, k, kayc] for kayc in K1) + 2.0 * data.tau3,
                name=f"agv_finish[{i},{k}]",
            )
            for label, times in (("s", s), ("f", f), ("h", h), ("o", o)):
                model.addGenConstrIndicator(z[i, k], False, times[i, k] == 0.0, name=f"agv_{label}_active[{i},{k}]")

    for k in K2:
        for i in agv_tasks:
            for j in agv_tasks:
                if i == j:
                    continue
                reset_time = gp.quicksum(_param(data.m_agv_to_bay, b) * psi[i, b] for b in B) + data.tau1
                model.addGenConstrIndicator(
                    y[i, j, k], True, s[j, k] >= f[i, k] + reset_time,
                    name=f"agv_sequence[{i},{j},{k}]",
                )

    # 公式 (27)-(30)：IT 作业时间关系。
    for i in it_tasks:
        it_to_track = gp.quicksum(_param(data.m_it_bay_to_track, b) * psi[i, b] for b in B)
        # 式 (28) 为行间载荷移动时间加两次吊具时间；式 (33) 另行要求四次吊具。
        ayc_loaded_time = ayc_vertical_duration(i) - 2.0 * data.tau3
        for k in K3:
            model.addConstr(o[i, k] >= h[i, k], name=f"it_idle_after_occupied[{i},{k}]")
            model.addGenConstrIndicator(
                z[i, k], True,
                s[i, k] >= o[i, k] + gp.quicksum(W2[i, k, kayc] for kayc in K1) + ayc_loaded_time,
                name=f"it_start_after_ayc_load[{i},{k}]",
            )
            model.addGenConstrIndicator(z[i, k], True, f[i, k] >= s[i, k] + it_to_track + data.tau2, name=f"it_finish[{i},{k}]")
            for label, times in (("s", s), ("f", f), ("h", h), ("o", o)):
                model.addGenConstrIndicator(z[i, k], False, times[i, k] == 0.0, name=f"it_{label}_active[{i},{k}]")

    # 公式 (30)：IT 的到达时刻由其路径中的唯一前序节点精确定义。
    for k in K3:
        for i in [DEPOT] + it_tasks:
            for j in it_tasks:
                if i == j:
                    continue
                travel_back = gp.quicksum(
                    _param(data.m_it_track_to_bay, b) * psi[j, b]
                    for b in B
                )
                arrival_time = travel_back if i == DEPOT else f[i, k] + travel_back
                model.addGenConstrIndicator(
                    y[i, j, k], True, h[j, k] == arrival_time,
                    name=f"it_arrival_def[{i},{j},{k}]",
                )

    for i, k in h_keys:
        model.addConstr(
            vehicle_bay_wait[i, k] == o[i, k] - h[i, k],
            name=f"vehicle_bay_wait_def[{i},{k}]",
        )

    # 公式 (31)-(33)、(43)-(44)：AYC 与车辆之间的时间耦合及精确等待时间。
    coupled: Dict[Tuple[Task, Equipment, Equipment], gp.Var] = {}
    for i in I:
        for kayc in K1:
            for kv in K2 + K3:
                if (i, kv) not in z:
                    continue
                # 仅在 AYC 和车辆同时被选中时定义时间差，否则固定为 0。
                active = model.addVar(vtype=GRB.BINARY, name=f"coupled[{i},{kayc},{kv}]")
                coupled[i, kayc, kv] = active
                model.addGenConstrAnd(active, [Y[i, kayc], z[i, kv]], name=f"coupled_def[{i},{kayc},{kv}]")
                model.addGenConstrIndicator(
                    active, True, s[i, kayc] >= o[i, kv],
                    name=f"ayc_after_vehicle_arrival[{i},{kayc},{kv}]",
                )
                w2_diff = model.addVar(
                    lb=-time_horizon,
                    ub=time_horizon,
                    name=f"W2_difference[{i},{kv},{kayc}]",
                )
                model.addGenConstrIndicator(
                    active, True, w2_diff == s[i, kayc] - o[i, kv],
                    name=f"W2_difference_def[{i},{kv},{kayc}]",
                )
                model.addGenConstrIndicator(active, False, w2_diff == 0.0, name=f"W2_inactive[{i},{kv},{kayc}]")
                model.addGenConstrMax(
                    W2[i, kv, kayc],
                    [w2_diff],
                    constant=0.0,
                    name=f"vehicle_wait_def[{i},{kv},{kayc}]",
                )

                w1_diff = model.addVar(
                    lb=-time_horizon,
                    ub=time_horizon,
                    name=f"W1_difference[{i},{kayc},{kv}]",
                )
                model.addGenConstrIndicator(
                    active, True, w1_diff == o[i, kv] - ayc_arrival[i, kayc],
                    name=f"W1_difference_def[{i},{kayc},{kv}]",
                )
                model.addGenConstrIndicator(active, False, w1_diff == 0.0, name=f"W1_inactive[{i},{kayc},{kv}]")
                model.addGenConstrMax(
                    W1[i, kayc, kv],
                    [w1_diff],
                    constant=0.0,
                    name=f"ayc_wait_def[{i},{kayc},{kv}]",
                )

    for i in I:
        for kayc in K1:
            model.addConstr(
                wait1_agv[i, kayc]
                == gp.quicksum(W1[i, kayc, k] for k in K2 if (i, k) in z),
                name=f"wait1_agv_def[{i},{kayc}]",
            )
            model.addConstr(
                wait1_it[i, kayc]
                == gp.quicksum(W1[i, kayc, k] for k in K3 if (i, k) in z),
                name=f"wait1_it_def[{i},{kayc}]",
            )
            model.addGenConstrMax(
                wait1max[i, kayc],
                [wait1_agv[i, kayc], wait1_it[i, kayc]],
                name=f"wait1_max_def[{i},{kayc}]",
            )

    for i in agv_tasks:
        for kagv in K2:
            for kayc in K1:
                model.addGenConstrIndicator(
                    coupled[i, kayc, kagv], True, f[i, kagv] >= s[i, kayc] + 2.0 * data.tau3,
                    name=f"agv_release_after_ayc[{i},{kagv},{kayc}]",
                )

    for i in it_tasks:
        dur = ayc_vertical_duration(i)
        for kit in K3:
            for kayc in K1:
                model.addGenConstrIndicator(
                    coupled[i, kayc, kit], True, s[i, kit] >= s[i, kayc] + dur,
                    name=f"it_after_ayc[{i},{kit},{kayc}]",
                )

    # 公式 (34)：直接换装任务中，IT 作业需在 AGV 作业完成后开始。
    for i in I2:
        for kit in K3:
            for kagv in K2:
                active = model.addVar(vtype=GRB.BINARY, name=f"direct_vehicle_pair[{i},{kit},{kagv}]")
                model.addGenConstrAnd(active, [z[i, kit], z[i, kagv]], name=f"direct_vehicle_pair_def[{i},{kit},{kagv}]")
                model.addGenConstrIndicator(
                    active, True, s[i, kit] >= f[i, kagv],
                    name=f"direct_it_after_agv[{i},{kit},{kagv}]",
                )

    # ------------------------------------------------------------------
    # 公式 (35)-(37)：船舶/列车时间窗释放约束。
    # ------------------------------------------------------------------

    for i in agv_tasks:
        for k in K2:
            for u in U2:
                if int(data.D.get((i, u), 0)) == 1:
                    model.addGenConstrIndicator(
                        z[i, k], True, s[i, k] - data.tau1 >= _param(data.A_start, u),
                        name=f"ship_release_agv[{i},{k},{u}]",
                    )

    for i in it_tasks:
        for k in K3:
            for u in U1:
                if int(data.D.get((i, u), 0)) == 1:
                    model.addGenConstrIndicator(
                        z[i, k], True, f[i, k] - data.tau2 >= _param(data.A_start, u),
                        name=f"train_release_it[{i},{k},{u}]",
                    )

    # 公式 (37) 已合并到 ayc_arrival：首任务到达时刻严格等于
    # max_u A_start[u] 加水平/纵向移动时间的最大值。

    # ------------------------------------------------------------------
    # 公式 (38)-(42)：两台 AYC 之间的安全距离约束。
    #
    # 原论文通过 min/max 逻辑仅在干涉区域内激活该规则。
    # 这里使用二进制变量 close_pair 作为激活变量：
    # 当两个任务的贝位距离不超过 Gamma 时，close_pair = 1。
    # ------------------------------------------------------------------

    def add_ordered_nonoverlap(
        active: gp.Var,
        order_var: gp.Var,
        forward: gp.TempConstr,
        backward: gp.TempConstr,
        label: str,
    ) -> None:
        """激活时按顺序选择一个不重叠方向，未激活时两个方向均不约束时间。"""

        first = model.addVar(vtype=GRB.BINARY, name=f"{label}_forward")
        second = model.addVar(vtype=GRB.BINARY, name=f"{label}_backward")
        model.addGenConstrAnd(first, [active, order_var], name=f"{label}_forward_def")
        model.addConstr(first + second == active, name=f"{label}_direction")
        model.addGenConstrIndicator(first, True, forward, name=f"{label}_i_before_j")
        model.addGenConstrIndicator(second, True, backward, name=f"{label}_j_before_i")

    close_pair: Dict[Tuple[Task, Task], gp.Var] = {}
    delta_safe: Dict[Tuple[Task, Task], gp.Var] = {}
    safe_time_ub = (data.Gamma + 1) * data.d1 / (0.3 * data.v)
    for i, j in combinations(I, 2):
        diff = model.addVar(lb=-bay_span, ub=bay_span, name=f"safety_bay_diff[{i},{j}]")
        absdist = model.addVar(lb=0.0, ub=bay_span, name=f"safety_bay_absdist[{i},{j}]")
        close_pair[i, j] = model.addVar(vtype=GRB.BINARY, name=f"safety_close[{i},{j}]")
        delta_safe[i, j] = model.addVar(lb=0.0, ub=safe_time_ub, name=f"Delta_safe[{i},{j}]")

        model.addConstr(diff == bay_pos[j] - bay_pos[i], name=f"safety_diff_def[{i},{j}]")
        model.addGenConstrAbs(absdist, diff, name=f"safety_abs_def[{i},{j}]")
        # 贝位编号为整数：远距离至少为 Gamma+1，避免 1e-6 与可行性容差混淆。
        model.addGenConstrIndicator(close_pair[i, j], True, absdist <= data.Gamma, name=f"safety_close_ub[{i},{j}]")
        model.addGenConstrIndicator(close_pair[i, j], False, absdist >= data.Gamma + 1, name=f"safety_close_lb[{i},{j}]")
        safe_span = ((data.Gamma + 1) - absdist) * data.d1 / (0.3 * data.v)
        model.addGenConstrIndicator(
            close_pair[i, j], True, delta_safe[i, j] == safe_span,
            name=f"Delta_safe_def[{i},{j}]",
        )
        model.addGenConstrIndicator(
            close_pair[i, j], False, delta_safe[i, j] == 0.0,
            name=f"Delta_safe_active[{i},{j}]",
        )

        # 式 (38)-(40) 使用 s-max(W1)，安全间隔必须覆盖 AYC 等待车辆的时间，
        # 不能只检查吊具开始作业的 s；原文遗漏的后继任务撇号按 j 补正。
        for ka, kb in ((K1[0], K1[1]), (K1[1], K1[0])):
            active = model.addVar(vtype=GRB.BINARY, name=f"safety_active[{i},{j},{ka},{kb}]")
            model.addGenConstrAnd(active, [close_pair[i, j], Y[i, ka], Y[j, kb]], name=f"safety_active_def[{i},{j},{ka},{kb}]")
            add_ordered_nonoverlap(
                active, theta[i, j],
                s[j, kb] - wait1max[j, kb] >= f[i, ka] + delta_safe[i, j],
                s[i, ka] - wait1max[i, ka] >= f[j, kb] + delta_safe[i, j],
                f"safety[{i},{j},{ka},{kb}]",
            )

    # ------------------------------------------------------------------
    # 公式 (45)-(48)：同类车辆在同一交接点的占用顺序。
    #
    # 每个任务在 AGV/IT 类别中都只选择一台车辆，因此可直接对选中车辆的
    # h、o 和释放时刻求和，形成任务级占用约束。该形式与逐车辆建立 chi/w
    # 的作用一致，但变量规模由“任务×车辆”的平方降为任务数的平方。
    # ------------------------------------------------------------------

    def add_same_bay_nonoverlap(
        tasks: List[Task],
        vehicles: List[Equipment],
        release_times: gp.tupledict,
        label: str,
    ) -> None:
        task_h = {i: gp.quicksum(h[i, k] for k in vehicles) for i in tasks}
        task_o = {i: gp.quicksum(o[i, k] for k in vehicles) for i in tasks}
        task_release_time = {
            i: gp.quicksum(release_times[i, k] for k in vehicles)
            for i in tasks
        }

        for i, j in combinations(tasks, 2):
            diff = model.addVar(
                lb=-(max_bay - min_bay),
                ub=max_bay - min_bay,
                name=f"{label}_same_bay_diff[{i},{j}]",
            )
            absdist = model.addVar(
                lb=0.0,
                ub=max_bay - min_bay,
                name=f"{label}_same_bay_absdist[{i},{j}]",
            )
            same_bay = model.addVar(
                vtype=GRB.BINARY,
                name=f"{label}_same_bay[{i},{j}]",
            )
            order_var = model.addVar(
                vtype=GRB.BINARY,
                name=f"{label}_same_bay_order[{i},{j}]",
            )
            model.addConstr(
                diff == bay_pos[j] - bay_pos[i],
                name=f"{label}_same_bay_diff_def[{i},{j}]",
            )
            model.addGenConstrAbs(
                absdist,
                diff,
                name=f"{label}_same_bay_abs_def[{i},{j}]",
            )
            model.addConstr(
                absdist <= bay_span * (1 - same_bay),
                name=f"{label}_same_bay_match_ub[{i},{j}]",
            )
            model.addConstr(
                absdist >= 1.0 - same_bay,
                name=f"{label}_same_bay_match_lb[{i},{j}]",
            )
            add_ordered_nonoverlap(
                same_bay, order_var,
                task_o[j] >= task_release_time[i],
                task_o[i] >= task_release_time[j],
                f"{label}_same_bay[{i},{j}]",
            )

    # AGV 占用交接点直至 f；IT 在 s 时离开交接点，不能错误延长到 f。
    add_same_bay_nonoverlap(agv_tasks, K2, f, "agv")
    add_same_bay_nonoverlap(it_tasks, K3, s, "it")

    # ------------------------------------------------------------------
    # 公式 (50)-(52)：变量取值范围已在创建变量时设置。
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 目标函数。
    # ------------------------------------------------------------------

    # AYC 工作负载指标：空驶距离、任务数量和完工时间。
    # 论文公式 (1)、(2) 的求和范围为 i,j in I，因此不计虚拟起终点弧。
    objective_ayc_arc_keys = [
        (i, j, k)
        for i, j, k in ayc_arc_keys
        if i != DEPOT and j != DEPOT
    ]
    # 两台 AYC 都必须使用：单台至多承担 |I|-1 个任务和 |I|-2 条内部弧。
    workload_distance_ub = max(0, len(I) - 2) * max_empty_distance
    workload_dist = model.addVars(K1, lb=0.0, ub=workload_distance_ub, name="workload_empty_distance")
    workload_count = model.addVars(K1, lb=1.0, ub=len(I) - 1, name="workload_task_count")
    makespan = model.addVars(K1, lb=0.0, ub=time_horizon, name="ayc_makespan")

    for k in K1:
        model.addConstr(
            workload_dist[k]
            == gp.quicksum(
                E[i, j, k]
                for (i, j, kk) in objective_ayc_arc_keys
                if kk == k
            ),
            name=f"workload_dist_def[{k}]",
        )
        model.addConstr(workload_count[k] == gp.quicksum(Y[i, k] for i in I), name=f"workload_count_def[{k}]")
        model.addGenConstrMax(makespan[k], [f[i, k] for i in I], name=f"makespan_def[{k}]")

    # 1model_appendix.md 式 (64) 中 Z1 和 Z1' 共用的六个 max/min 指标。
    X1 = model.addVar(lb=0.0, ub=workload_distance_ub, name="X1_max_empty_distance")
    X2 = model.addVar(lb=0.0, ub=workload_distance_ub, name="X2_min_empty_distance")
    X3 = model.addVar(lb=1.0, ub=len(I) - 1, name="X3_max_task_count")
    X4 = model.addVar(lb=1.0, ub=len(I) - 1, name="X4_min_task_count")
    X5 = model.addVar(lb=0.0, ub=time_horizon, name="X5_max_makespan")
    X6 = model.addVar(lb=0.0, ub=time_horizon, name="X6_min_makespan")
    model.addGenConstrMax(X1, list(workload_dist.values()), name="X1_definition")
    model.addGenConstrMin(X2, list(workload_dist.values()), name="X2_definition")
    model.addGenConstrMax(X3, list(workload_count.values()), name="X3_definition")
    model.addGenConstrMin(X4, list(workload_count.values()), name="X4_definition")
    model.addGenConstrMax(X5, list(makespan.values()), name="X5_definition")
    model.addGenConstrMin(X6, list(makespan.values()), name="X6_definition")

    z1_original: gp.LinExpr | gp.QuadExpr | None = None
    if include_original_z1:
        # 原始 Z1 的三个 min/max 比值，由非凸双线性等式精确表示。
        ratio_distance = model.addVar(lb=0.0, ub=1.0, name="z1_distance_ratio")
        ratio_count = model.addVar(lb=0.0, ub=1.0, name="z1_count_ratio")
        ratio_makespan = model.addVar(lb=0.0, ub=1.0, name="z1_makespan_ratio")
        model.addQConstr(ratio_distance * X1 == X2, name="z1_distance_ratio_definition")
        model.addQConstr(ratio_count * X3 == X4, name="z1_count_ratio_definition")
        model.addQConstr(ratio_makespan * X5 == X6, name="z1_makespan_ratio_definition")
        distance_positive = model.addVar(
            vtype=GRB.BINARY,
            name="z1_distance_denominator_positive",
        )
        model.addGenConstrIndicator(
            distance_positive,
            False,
            X1,
            GRB.EQUAL,
            0.0,
            name="z1_distance_denominator_zero",
        )
        model.addGenConstrIndicator(
            distance_positive,
            True,
            X1,
            GRB.GREATER_EQUAL,
            data.d1,
            name="z1_distance_denominator_nonzero",
        )
        model.addGenConstrIndicator(
            distance_positive,
            False,
            ratio_distance,
            GRB.EQUAL,
            1.0,
            name="z1_zero_distance_is_balanced",
        )
        z1_original = (
            data.w1 * ratio_distance
            + data.w2 * ratio_count
            + data.w3 * ratio_makespan
        )

    # 近似等价后的 Z1'：不做任何归一化。
    z1_prime = (
        data.w1 * (X1 - X2)
        + data.w2 * (X3 - X4)
        + data.w3 * (X5 - X6)
    )

    # 公式 (2) 中的延误惩罚部分。
    for u in U1:
        for i in it_tasks:
            if int(data.D.get((i, u), 0)) == 1:
                for k in K3:
                    model.addConstr(train_delay[u] >= f[i, k] - _param(data.A_end, u), name=f"train_delay_def[{u},{i},{k}]")

    for u in U2:
        for i in agv_tasks:
            if int(data.D.get((i, u), 0)) == 1:
                for k in K2:
                    model.addConstr(ship_delay[u] >= s[i, k] - _param(data.A_end, u), name=f"ship_delay_def[{u},{i},{k}]")

    ayc_wait_cost = data.alpha1 * gp.quicksum(W1[i, kayc, kv] for (i, kayc, kv) in W1_keys)
    agv_wait_cost = data.alpha2 * (
        gp.quicksum(W2[i, kv, kayc] for (i, kv, kayc) in W2_keys if kv in K2)
        + gp.quicksum(vehicle_bay_wait[i, k] for k in K2 for i in agv_tasks)
    )
    it_wait_cost = data.alpha3 * (
        gp.quicksum(W2[i, kv, kayc] for (i, kv, kayc) in W2_keys if kv in K3)
        + gp.quicksum(vehicle_bay_wait[i, k] for k in K3 for i in it_tasks)
    )
    ayc_empty_cost = data.alpha4 * gp.quicksum(
        E[i, j, k]
        for i, j, k in objective_ayc_arc_keys
    )
    delay_cost = data.C2 * gp.quicksum(train_delay[u] for u in U1) + data.C3 * gp.quicksum(ship_delay[u] for u in U2)

    z2_operating_cost = data.C1 * (ayc_wait_cost + agv_wait_cost + it_wait_cost + ayc_empty_cost) + delay_cost

    # 默认目标与模型类型保持一致；exact_solver.py 会显式设置各阶段目标。
    if z1_original is not None:
        model.setObjective(z1_original, GRB.MAXIMIZE)
    else:
        model.setObjective(z1_prime, GRB.MINIMIZE)

    variables = {
        "x": x,
        "delta": delta,
        "psi": psi,
        "Y": Y,
        "z": z,
        "y": y,
        "s": s,
        "f": f,
        "h": h,
        "o": o,
        "E": E,
        "W1": W1,
        "W2": W2,
        "vehicle_bay_wait": vehicle_bay_wait,
        "ayc_arrival": ayc_arrival,
        "route_used": route_used,
        "train_delay": train_delay,
        "ship_delay": ship_delay,
        "z1_prime": z1_prime,
        "z2": z2_operating_cost,
        "time_unit_seconds": 1.0,
        "time_horizon_seconds": time_horizon,
    }
    if z1_original is not None:
        variables["z1_original"] = z1_original
    return model, variables


def build_original_z1_model(data: TerminalData) -> Tuple[gp.Model, Dict[str, Any]]:
    """构建含三个比值二次等式的原始 Z1 非凸模型。"""

    return build_model(data, include_original_z1=True)


def build_linear_z1_prime_z2_model(data: TerminalData) -> Tuple[gp.Model, Dict[str, Any]]:
    """构建不含原始 Z1 比值变量和二次约束的 Z1'/Z2 共用 MILP。"""

    return build_model(data, include_original_z1=False)


def make_appendix_travel_times(
    bays: Sequence[Bay],
    bay_length: float,
    agv_speed: float,
    it_speed: float,
) -> Tuple[Dict[Bay, float], Dict[Bay, float], Dict[Bay, float]]:
    """
    根据附录给出的车辆平均速度生成运输时间参数。

    附录给出了 AGV/IT 平均速度，但未给出每个贝位对应的精确路网距离。
    因此示例算例采用一个透明的一维贝位距离近似：
    - AGV 从海侧第一个贝位向后续贝位移动，时间随贝位编号增加而增加。
    - IT 从铁路侧最后一个贝位向前序贝位移动，时间随距离增加而增加。

    若有真实码头算例数据，应使用实测运输时间替换这里生成的字典。
    """

    sorted_bays = sorted(int(b) for b in bays)
    min_bay = min(sorted_bays)
    max_bay = max(sorted_bays)

    m_agv_to_bay = {
        b: (abs(b - min_bay) + 1) * bay_length / agv_speed
        for b in sorted_bays
    }
    m_it_bay_to_track = {
        b: (abs(max_bay - b) + 1) * bay_length / it_speed
        for b in sorted_bays
    }
    m_it_track_to_bay = dict(m_it_bay_to_track)
    return m_agv_to_bay, m_it_bay_to_track, m_it_track_to_bay


