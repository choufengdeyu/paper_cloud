"""Gurobi 精确求解与结果提取模块。

本文件分别最大化原始 Z1、最小化近似 Z1'、最小化 Z2。三个阶段各自构建
新模型，不固定前一阶段的目标值；仅 Z1 阶段包含三个非凸比值约束。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

# 求解模块统一控制 Python 侧计算库和 Gurobi 使用的线程数。
# 这里预留 3 个逻辑线程给系统和其他程序，且必须在导入 gurobipy 前设置。
MAX_LOGICAL_THREADS = os.cpu_count() or 1
SOLVER_THREADS = max(1, MAX_LOGICAL_THREADS - 3)
for env_name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[env_name] = str(SOLVER_THREADS)

import gurobipy as gp
from gurobipy import GRB

try:
    from .model import TerminalData, build_original_z1_model, build_linear_z1_prime_z2_model
    from .result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run
except ImportError:
    from model import TerminalData, build_original_z1_model, build_linear_z1_prime_z2_model
    from result_io import finish_run, get_default_seed, resolve_seed, save_run, start_run





STATUS_NAMES = {
    GRB.LOADED: "LOADED",
    GRB.OPTIMAL: "OPTIMAL",
    GRB.INFEASIBLE: "INFEASIBLE",
    GRB.INF_OR_UNBD: "INF_OR_UNBD",
    GRB.UNBOUNDED: "UNBOUNDED",
    GRB.CUTOFF: "CUTOFF",
    GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
    GRB.NODE_LIMIT: "NODE_LIMIT",
    GRB.TIME_LIMIT: "TIME_LIMIT",
    GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
    GRB.INTERRUPTED: "INTERRUPTED",
    GRB.NUMERIC: "NUMERIC",
    GRB.SUBOPTIMAL: "SUBOPTIMAL",
    GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
}


def _stage_log_path(base_path: Path, stage: str) -> Path:
    """根据基础日志路径生成 Z1 或 Z2 阶段的日志文件名。"""

    suffix = base_path.suffix or ".log"
    return base_path.with_name(f"{base_path.stem}_{stage}{suffix}")


def _stage_summary(model: gp.Model, objective_value: float | None) -> Dict[str, Any]:
    """保存一次 optimize 调用的状态、目标值和运行信息。"""

    summary: Dict[str, Any] = {
        "status": STATUS_NAMES.get(model.Status, f"STATUS_{model.Status}"),
        "solution_count": model.SolCount,
        "runtime_seconds": model.Runtime,
        "objective_value": objective_value,
    }
    if model.SolCount > 0:
        summary["best_bound"] = model.ObjBound
        summary["mip_gap"] = model.MIPGap
        # OPTIMAL 不代表数值残差一定合格；检查线性、广义、二次约束及整数性。
        summary["quality"] = {
            "max_violation": model.MaxVio,
            "constraint_violation": model.ConstrVio,
            "bound_violation": model.BoundVio,
            "integrality_violation": model.IntVio,
        }
        reliable = (
            model.ConstrVio <= model.Params.FeasibilityTol
            and model.BoundVio <= model.Params.FeasibilityTol
            and model.IntVio <= model.Params.IntFeasTol
        )
        summary["solution_reliable"] = reliable
        model.message(f"Solution quality check: {summary['quality']}; reliable={reliable}")
        if not reliable:
            summary["solver_status"] = summary["status"]
            summary["status"] = "NUMERICAL_VIOLATION"
            summary["objective_value"] = None
    summary["quadratic_constraints"] = model.NumQConstrs
    return summary


def _chosen_equipment(tasks: Iterable[Any], equipment: Iterable[Any], variables: Any) -> Dict[str, str | None]:
    """从二进制分配变量中提取每个任务选中的设备。"""

    result: Dict[str, str | None] = {}
    for task in tasks:
        chosen = [str(item) for item in equipment if variables[task, item].X > 0.5]
        result[str(task)] = chosen[0] if chosen else None
    return result


def extract_solution(
    instance_id: int,
    model: gp.Model,
    variables: Mapping[str, Any],
    data: TerminalData,
    stages: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """提取三个独立目标的阶段结果；最终调度属于 Z2，不拼成 Pareto 点。"""

    final_stage = stages.get("z2", stages["z1_prime"])
    result: Dict[str, Any] = {
        "instance_id": instance_id,
        "optimization_method": "independent_z1_z1_prime_z2",
        "objective_1": "z1_original",
        "objective_approximation": "z1_prime",
        "objective_2": "z2",
        "status": final_stage["status"],
        "runtime_seconds": sum(float(stage["runtime_seconds"]) for stage in stages.values()),
        "stages": dict(stages),
        "model_size": {
            "variables": model.NumVars,
            "constraints": model.NumConstrs,
        },
        "scale": {
            "tasks": len(data.I1) + len(data.I2) + len(data.I3),
            "I1": len(data.I1),
            "I2": len(data.I2),
            "I3": len(data.I3),
            "vehicle_tasks": len(data.I1) + 2 * len(data.I2) + len(data.I3),
            "agvs": len(data.K2),
            "its": len(data.K3),
            "ships": len(data.U2),
            "trains": len(data.U1),
        },
    }
    result["objectives"] = {
        "z1_original_value": stages["z1_original"]["objective_value"],
        "z1_prime_value": stages.get("z1_prime", {}).get("objective_value"),
        "z2_operating_cost": stages.get("z2", {}).get("objective_value"),
    }
    if model.SolCount == 0:
        return result
    result["ayc1_right_boundary"] = variables["x"].X
    result["direct_task_bays"] = {
        str(task): next(
            (int(bay) for bay in data.B if variables["delta"][task, bay].X > 0.5),
            None,
        )
        for task in data.I2
    }
    all_tasks = list(data.I1) + list(data.I2) + list(data.I3)
    result["ayc_assignments"] = _chosen_equipment(all_tasks, data.K1, variables["Y"])
    result["agv_assignments"] = _chosen_equipment(
        list(data.I1) + list(data.I2), data.K2, variables["z"]
    )
    result["it_assignments"] = _chosen_equipment(
        list(data.I2) + list(data.I3), data.K3, variables["z"]
    )
    return result

# 精确法默认参数；命令行或 Python 显式传入的值优先于这些默认值。

def solve_instance(
    instance_id: int,
    data: TerminalData,
    log_path: str | Path,
    solution_path: str | Path,
    time_limit: float | None = 3600,
    mip_gap: float | None = 0.01,
    show_console: bool = True,
    threads: int | None = None,
    seed: int | None = 2026,
    metric_config_path: str | Path | None = None,
    data_seed: int | None = None,
) -> Dict[str, Any]:
    """用三个新模型分别求解 Z1、Z1'、Z2，各阶段不固定其他目标。"""

    # 命令行省略参数时会显式传入 None，因此也要在此回退到精确法默认值。
    time_limit = DEFAULT_TIME_LIMIT if time_limit is None else time_limit
    mip_gap = DEFAULT_MIP_GAP if mip_gap is None else mip_gap
    run_clock = start_run()
    # 命令行/Python 显式参数优先；未指定时沿用算法定义中的默认种子。
    seed = resolve_seed("exact", instance_id, seed, default_seed=get_default_seed(solve_instance))

    log_path = Path(log_path)
    solution_path = Path(solution_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)

    z1_original_log_path = _stage_log_path(log_path, "z1_original")
    z1_prime_log_path = _stage_log_path(log_path, "z1_prime")
    z2_log_path = _stage_log_path(log_path, "z2")
    for stage_log_path in (z1_original_log_path, z1_prime_log_path, z2_log_path):
        stage_log_path.unlink(missing_ok=True)
    if threads is None:
        threads = SOLVER_THREADS
    if threads < 1:
        raise ValueError("Gurobi 线程数量必须至少为 1。")

    def configure_model(model: gp.Model, requires_nonconvex: bool) -> None:
        """统一参数，并确保只有原始 Z1 模型含比值二次约束。"""

        model.Params.LogToConsole = int(show_console)
        model.Params.Threads = threads
        model.Params.Seed = seed
        model.Params.NumericFocus = 2
        model.update()
        expected = 3 if requires_nonconvex else 0
        if model.NumQConstrs != expected or model.NumQNZs != 0:
            raise ValueError("原始 Z1 必须含 3 条二次约束，Z1'/Z2 不得包含二次项。")
        model.Params.NonConvex = 2 if requires_nonconvex else 0
        # --time-limit：单个目标阶段的求解经过时间上限（秒），Z1、Z1'、Z2 各自计时。
        # 默认 3600 秒；修改文件顶部 DEFAULT_TIME_LIMIT 可调整默认值。
        # 覆盖示例：命令行追加 --time-limit 120，或 Python 调用时传入 time_limit=120。
        # 命令行要求该值大于 0；省略参数或传入 None 时使用默认值。
        model.Params.TimeLimit = time_limit
        # --mip-gap：允许的相对最优间隙，0.01 表示 1%；达到容许范围可提前停止。
        # 三个目标阶段默认均为 0.01；修改文件顶部 DEFAULT_MIP_GAP 可调整默认值。
        # 覆盖示例：命令行追加 --mip-gap 0.001，或 Python 调用时传入 mip_gap=0.001。
        # 改为 0.001 表示 0.1%，精度要求更严格，通常需要更长时间；命令行允许范围为 [0, 1]。
        # 省略参数或传入 None 时使用默认值；显式传入 0 时保留 0，不回退为 0.01。
        model.Params.MIPGap = mip_gap

    # 每个目标独立构建和销毁模型，避免带入固定目标约束或上一阶段的搜索状态。
    stages: Dict[str, Mapping[str, Any]] = {}
    stage_specs = (
        ("z1_original", build_original_z1_model, GRB.MAXIMIZE, z1_original_log_path),
        ("z1_prime", build_linear_z1_prime_z2_model, GRB.MINIMIZE, z1_prime_log_path),
        ("z2", build_linear_z1_prime_z2_model, GRB.MINIMIZE, z2_log_path),
    )
    for name, builder, sense, stage_log in stage_specs:
        model, variables = builder(data)
        try:
            configure_model(model, requires_nonconvex=name == "z1_original")
            model.Params.LogFile = str(stage_log.resolve())
            model.setObjective(variables[name], sense)
            model.optimize()
            value = variables[name].getValue() if model.SolCount > 0 else None
            summary = _stage_summary(model, value)
            summary["log_file"] = str(stage_log.resolve())
            stages[name] = summary
            if name == "z2":
                result = extract_solution(instance_id, model, variables, data, stages)
        finally:
            model.dispose()
    result["seed"] = seed
    result["pareto_front"] = None
    return save_run(finish_run(result, run_clock), data, log_path, solution_path, metric_config_path, data_seed)
