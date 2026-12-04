"""统一 SP/GD/HV 评价、固定基准与历史结果重评，不执行任何搜索。

    HV 共同边界尚未建立：HV 暂报 NA；收集多算法、多种子前沿后运行 python src/indicators.py --refresh-hv。
    五算法 seed=1 经验参考前沿及统一重评：python src/indicators.py --build-reference-fronts。
    复用已保存的 seed=1 基准评价同实例全部种子：python src/indicators.py --evaluate-all-seeds。
"""

from __future__ import annotations

from dataclasses import fields
from copy import deepcopy
from datetime import datetime
import argparse
import csv
import glob
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from statistics import stdev
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence, Tuple


Point = Tuple[float, float]
METRIC_CONFIG_DIR = "metric_config_sp_gd"
METRIC_NAMES = ("SP", "GD", "HV")
HV_REFERENCE_POINT = (1.1, 1.1)
HV_PROTOCOL_VERSION = "hv-one-minus-z1-z2-minmax-v1"
REFERENCE_METHODS = ("rlhha", "mopso", "moead", "nsga2", "qlmopso")
REFERENCE_SEED = 1
REFERENCE_GD_DISTANCE = "mean_euclidean_to_reference_front"
CSV_DIAGNOSTIC_FIELDS = frozenset({"pareto_size", "metric_config_id", "metric_status", "status"})


def nondominated_points(evaluations: Iterable[Any]) -> list[Point]:
    """按最大化 Z1、最小化 Z2，过滤不可行、非有限、重复及被支配目标点。"""

    points = sorted({
        (float(item.z1), float(item.z2)) for item in evaluations
        if item.plan.get("feasible", False)
        and math.isfinite(item.z1) and math.isfinite(item.z2)
    }, key=lambda point: (-point[0], point[1]))
    front, best_cost = [], math.inf
    for point in points:
        if point[1] < best_cost:
            front.append(point)
            best_cost = point[1]
    return front


def hypervolume(points: Sequence[Point], reference: Point) -> float:
    """精确计算二维最小化 HV 的矩形并集面积，扫描时扣除重叠区域。"""

    if len(reference) != 2 or not all(math.isfinite(value) for value in reference):
        raise ValueError("HV 参考点必须是二维有限数值。")
    if any(len(point) != 2 or not all(math.isfinite(value) for value in point) for point in points):
        raise ValueError("HV 目标点必须是二维有限数值。")
    if any(point[axis] > reference[axis] for point in points for axis in range(2)):
        raise ValueError("HV 目标点超出固定参考点，不能静默裁剪或修改参考点。")
    area, best_y = 0.0, reference[1]
    for x, y in sorted(set(points)):
        if y < best_y:
            area += (reference[0] - x) * (best_y - y)
            best_y = y
    return area


def spacing(points: Sequence[Point]) -> float | None:
    """按式 (67) 计算最近邻曼哈顿距离的样本标准差；少于两点时无定义。"""

    if any(len(point) != 2 or not all(math.isfinite(value) for value in point) for point in points):
        raise ValueError("SP 目标点必须是二维有限数值。")
    if len(points) < 2:
        return None
    distances = [min(
        abs(point[0] - other[0]) + abs(point[1] - other[1])
        for j, other in enumerate(points) if i != j
    ) for i, point in enumerate(points)]
    return stdev(distances)


def generational_distance(points: Sequence[Point], ideal: Point) -> float | None:
    """按式 (63) 计算到单一理想点的平均欧氏距离，不是经典真实前沿 GD。"""

    if len(ideal) != 2 or not all(math.isfinite(value) for value in ideal):
        raise ValueError("GD 理想点必须是二维有限数值。")
    if any(len(point) != 2 or not all(math.isfinite(value) for value in point) for point in points):
        raise ValueError("GD 目标点必须是二维有限数值。")
    if not points:
        return None
    return math.fsum(math.hypot(point[0] - ideal[0], point[1] - ideal[1]) for point in points) / len(points)


def reference_generational_distance(points: Sequence[Point], reference: Sequence[Point]) -> float | None:
    """参考前沿模式：各待评点到参考前沿最近点的欧氏距离均值，即 GD 的 p=1 形式。"""

    if not reference:
        raise ValueError("GD 参考前沿不能为空。")
    if any(len(point) != 2 or not all(math.isfinite(value) for value in point)
           for point in [*points, *reference]):
        raise ValueError("GD 目标点及参考前沿必须是二维有限数值。")
    if not points:
        return None
    return math.fsum(min(math.dist(point, other) for other in reference) for point in points) / len(points)


def scaled_points(points: Sequence[Point], scale: float) -> list[Point]:
    """仅在指标副本上变换为 (scale*(1-Z1),Z2)，不改写数学模型与原始输出。"""

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("第一目标的放大系数必须是正的有限数值。")
    if any(len(point) != 2 or not all(math.isfinite(value) for value in point) for point in points):
        raise ValueError("原始目标点必须是二维有限数值。")
    result = [(scale * (1.0 - z1), z2) for z1, z2 in points]
    if any(not all(math.isfinite(value) for value in point) for point in result):
        raise ValueError("目标放大后溢出，请检查缩放系数与原始目标。")
    return result


def _mean_scale(points: Sequence[Point]) -> tuple[float, float, float]:
    """按文档匹配两目标均值，返回放大系数、平均 1-Z1 与平均 Z2，不需要理想点。"""

    if not points:
        return 1.0, 0.0, 0.0
    mean_first = math.fsum(1.0 - z1 for z1, _ in points) / len(points)
    mean_cost = math.fsum(z2 for _, z2 in points) / len(points)
    if mean_first < 0 or mean_cost < 0:
        raise ValueError("论文均值放大公式要求平均 1-Z1 与平均 Z2 非负，请检查目标定义。")
    scale = mean_cost / mean_first if mean_first > 0 and mean_cost > 0 else 1.0
    return scale, mean_first, mean_cost


def spacing_scale(points: Sequence[Point], config: Mapping[str, Any]) -> float:
    """SP 优先沿用显式固定尺度，缺省使用当前解集均值；不读取 GD 的理想点。"""

    scale = config.get("scale")
    return _mean_scale(points)[0] if scale is None else float(scale)


def _canonical(value: Any) -> Any:
    """将含元组键的模型参数转成稳定 JSON 结构，用于识别问题数据是否变化。"""

    if isinstance(value, Mapping):
        return [[repr(key), _canonical(item)] for key, item in sorted(value.items(), key=lambda pair: repr(pair[0]))]
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def data_signature(data: Any) -> str:
    """时间限制和 gap 不属于问题数据；其余模型参数均纳入数据指纹。"""

    payload = {field.name: _canonical(getattr(data, field.name)) for field in fields(data)
               if field.name not in {"time_limit", "mip_gap"}}
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _current_hv_protocol(hv: Mapping[str, Any]) -> dict[str, Any]:
    """仅在内存中升级旧 HV：保留同算例 Z2 上下界，移除 Z1 的 min-max。"""

    result = deepcopy(dict(hv))
    if result.get("objective_transform") == ["-Z1", "Z2"]:
        result.update(objective_transform=["1-Z1", "Z2"], normalization="z2_minmax",
                      version=HV_PROTOCOL_VERSION, reference_point=list(HV_REFERENCE_POINT),
                      reference_rule="fixed_10_percent_normalized_margin")
        if result.get("source") != "pending_pilot":
            if any(not isinstance(result.get(key), (list, tuple)) or len(result[key]) != 2
                   for key in ("lower", "upper")):
                raise ValueError("旧 HV 配置缺少有效的 Z2 上下界，不能迁移。")
            result["lower"], result["upper"] = [0.0, result["lower"][1]], [1.0, result["upper"][1]]
            if "degenerate_axes" in result:
                result["degenerate_axes"] = [axis for axis in result["degenerate_axes"] if axis == 1]
    return result


def default_hv_config(data: Any) -> dict[str, Any]:
    """无预实验基准时明确等待校准，不用模型时间域构造过松的成本上界。"""

    return {"source": "pending_pilot", "version": HV_PROTOCOL_VERSION,
            "objective_transform": ["1-Z1", "Z2"], "normalization": "z2_minmax",
            "lower": None, "upper": None, "reference_point": list(HV_REFERENCE_POINT)}


def default_config(instance_id: int, data: Any) -> dict[str, Any]:
    """没有预实验时仅将 GD 标记为待校准；SP 可以独立从当前解集计算。"""

    return {
        "schema_version": 2, "instance_id": instance_id, "data_signature": data_signature(data),
        "version": "sp-gd-hv-independent-v3", "source": "pending_pilot", "calibrated": False,
        "metrics": list(METRIC_NAMES), "objective_transform": ["scale*(1-Z1)", "Z2"],
        "sp_distance": "manhattan", "gd_distance": "mean_euclidean_to_ideal",
        "scale": None, "ideal": None, "ideal_source": None,
        "hv": default_hv_config(data),
    }


def validate_config(config: Mapping[str, Any], instance_id: int, data: Any) -> None:
    """拒绝旧版指标配置、错误实例、失效数据及无效的 SP/GD 参照系。"""

    if config.get("schema_version") != 2 or config.get("instance_id") != instance_id:
        raise ValueError("指标配置的版本或实例编号不匹配；请重新生成 SP/GD 配置。")
    if config.get("data_signature") != data_signature(data):
        raise ValueError("问题数据已改变，请使用新的指标配置目录，并重评同组历史结果。")
    if (config.get("metrics") != list(METRIC_NAMES)
            or config.get("objective_transform") != ["scale*(1-Z1)", "Z2"]
            or config.get("sp_distance") != "manhattan"
            or config.get("gd_distance") not in {"mean_euclidean_to_ideal", REFERENCE_GD_DISTANCE}):
        raise ValueError("指标配置必须采用 SP、GD、HV 及规定的目标变换。")
    hv = config.get("hv")
    if (not isinstance(hv, Mapping) or hv.get("objective_transform") != ["1-Z1", "Z2"]
            or hv.get("normalization") != "z2_minmax"):
        raise ValueError("HV 必须使用 (1-Z1,Z2) 最小化空间，且只对 Z2 做 min-max 归一化。")
    pending_hv = hv.get("source") == "pending_pilot"
    if pending_hv and (hv.get("lower") is not None or hv.get("upper") is not None):
        raise ValueError("HV 待校准配置不能含有临时估计的归一化边界。")
    for name in (("reference_point",) if pending_hv else ("lower", "upper", "reference_point")):
        values = hv.get(name)
        if not isinstance(values, (list, tuple)) or len(values) != 2 or any(
            not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) for value in values
        ):
            raise ValueError(f"HV 配置 {name} 必须包含两个有限数值。")
    if not pending_hv and any(high <= low or not math.isfinite(high-low) for low, high in zip(hv["lower"], hv["upper"])):
        raise ValueError("HV 每维归一化上界必须严格大于下界，且跨度有限。")
    if not pending_hv and (hv["lower"][0] != 0.0 or hv["upper"][0] != 1.0):
        raise ValueError("HV 第一维必须原样使用 1-Z1，禁止用预实验极值再次归一化。")
    if any(value <= 1.0 for value in hv["reference_point"]):
        raise ValueError("HV 归一化参考点必须严格劣于上界 (1,1)。")
    if config.get("calibrated") is False:
        if config.get("gd_distance") == REFERENCE_GD_DISTANCE:
            raise ValueError("参考前沿 GD 必须提供已校准的非空参考前沿。")
        if config.get("source") != "pending_pilot" or config.get("ideal") is not None:
            raise ValueError("GD 待校准配置不能含有未经确认的理想点。")
        # 固定 SP 尺度可以单独指定，不要求同时提供 GD 理想点。
        scale = config.get("scale")
        if scale is not None and (not isinstance(scale, (int, float)) or isinstance(scale, bool)
                                  or not math.isfinite(scale) or scale <= 0):
            raise ValueError("指标配置 scale 必须是正的有限数值。")
        return
    if config.get("calibrated") is not True:
        raise ValueError("指标配置必须明确声明 calibrated 状态。")
    scale, ideal = config.get("scale"), config.get("ideal")
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("指标配置 scale 必须是正的有限数值。")
    if config.get("gd_distance") == REFERENCE_GD_DISTANCE:
        reference = config.get("reference_front")
        if not isinstance(reference, (list, tuple)) or not reference or any(
            not isinstance(point, (list, tuple)) or len(point) != 2 or any(
                not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
                for value in point) for point in reference
        ):
            raise ValueError("GD reference_front 必须包含非空的原始 [Z1,Z2] 目标对。")
        if ideal is not None or config.get("ideal_source") is not None:
            raise ValueError("参考前沿 GD 不使用单一理想点，ideal 和 ideal_source 应为 null。")
        scaled_points(reference, scale)
        return
    if not isinstance(ideal, (list, tuple)) or len(ideal) != 2 or any(
        not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) for value in ideal
    ):
        raise ValueError("指标配置 ideal 必须包含原始坐标下的两个有限数值 [Z1,Z2]。")
    if config.get("ideal_source") not in {"empirical_pooled_extremes", "manual"}:
        raise ValueError("必须明确标注理想点来自经验极值还是手动指定。")
    scaled_points([tuple(ideal)], scale)


def load_or_create_config(path: str | Path, instance_id: int, data: Any) -> dict[str, Any]:
    """读取已有配置；缺少时只让 GD 等待校准，SP 仍可计算，不创建占位文件。"""

    path = Path(path)
    if not path.exists():
        return default_config(instance_id, data)
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    # 只在内存中为旧 SP/GD 配置补充 HV，保留原文件及已冻结的尺度、理想点。
    if config.get("schema_version") == 2 and config.get("metrics") == ["SP", "GD"]:
        config["metrics"] = list(METRIC_NAMES)
        config.setdefault("hv", default_hv_config(data))
    if isinstance(config.get("hv"), Mapping):
        config["hv"] = _current_hv_protocol(config["hv"])
    validate_config(config, instance_id, data)
    return config


def evaluate_front(evaluations: Iterable[Any], config: Mapping[str, Any]) -> tuple[dict[str, Any], list[Point]]:
    """SP、GD、HV 独立计算；GD 兼容旧理想点及新参考前沿，不修改算法内部反馈。"""

    front = nondominated_points(evaluations)
    payload = json.dumps(dict(config), sort_keys=True, allow_nan=False, separators=(",", ":"))
    config_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    sp, gd, hv_value, status = None, None, 0.0, "OK"
    if not front:
        status = "NO_FEASIBLE_FRONT"
    else:
        coordinates = scaled_points(front, spacing_scale(front, config))
        sp = spacing(coordinates)
        if sp is None:
            status = "SP_INSUFFICIENT_POINTS"
        elif len(front) == 2:
            status = "SP_TWO_POINTS"
        if not config["calibrated"]:
            status = "GD_PILOT_REQUIRED" if status == "OK" else status + ";GD_PILOT_REQUIRED"
        elif config.get("gd_distance") == REFERENCE_GD_DISTANCE:
            reference = scaled_points(config["reference_front"], config["scale"])
            gd = reference_generational_distance(coordinates, reference)
        else:
            ideal = scaled_points([tuple(config["ideal"])], config["scale"])[0]
            gd = generational_distance(coordinates, ideal)
            # 超过经验极值时仍报告距离，但不把它当真实最优差距。
            exceeded = any(
                z1 > config["ideal"][0] + max(1e-12, abs(config["ideal"][0]) * 1e-9)
                or z2 < config["ideal"][1] - max(1e-12, abs(config["ideal"][1]) * 1e-9)
                for z1, z2 in front
            )
            if exceeded:
                status = "IDEAL_POINT_EXCEEDED"
        hv_config = config["hv"]
        if hv_config.get("source") == "pending_pilot":
            hv_value = None
            status = "HV_PILOT_REQUIRED" if status == "OK" else status + ";HV_PILOT_REQUIRED"
        else:
            # 第一维仅统一方向，不再缩放；第二维读取同一算例当前共同上下界。
            cost_low, cost_high = hv_config["lower"][1], hv_config["upper"][1]
            hv_points = [(1.0 - z1, (z2 - cost_low) / (cost_high - cost_low)) for z1, z2 in front]
            reference = tuple(hv_config["reference_point"])
            if any(point[axis] >= reference[axis] for point in hv_points for axis in range(2)):
                hv_value = None
                status = "HV_REFERENCE_OUT_OF_RANGE" if status == "OK" else status + ";HV_REFERENCE_OUT_OF_RANGE"
            else:
                hv_value = hypervolume(hv_points, reference)
    return {"SP": sp, "GD": gd, "HV": hv_value, "pareto_size": len(front),
            "metric_config_id": config_id, "metric_status": status}, front


def _recover_indexed_run(path: Path, instance_id: int, signature: str,
                         run: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """只在全种子重评时，用索引和原始运行证据定位旧行；不重建已删除的元数据。"""

    try:
        from .result_io import (canonical_method, format_csv_number, format_experiment_time, read_log_metadata,
                                read_solution_index, read_table, solution_metadata_path, solution_record_location)
    except ImportError:
        from result_io import (canonical_method, format_csv_number, format_experiment_time, read_log_metadata,
                               read_solution_index, read_table, solution_metadata_path, solution_record_location)
    path = Path(path).resolve()
    if run is None and (path.parents[2].name != "pareto" or not path.parent.parent.name.startswith("ins_")):
        raise ValueError("缺失元数据的恢复只支持按实例/算法保存的独立前沿。")
    root = Path(run["root"]) if run is not None else path.parents[3]
    entries = [entry for entry in read_solution_index(root / "solutions")
               if (root / "pareto" / entry["pareto_path"]).resolve() == path
               and (run is None or entry["run_id"] == run["run_id"])]
    if len(entries) != 1:
        raise ValueError(f"前沿 {path} 无法通过运行索引唯一定位结果。")
    entry = entries[0]
    method = canonical_method(entry["method"])
    solution = (root / "solutions" / entry["solution_path"]).resolve()
    records = read_table(solution)
    position = int(entry["solution_row"]) - 1
    if position >= len(records):
        raise ValueError(f"前沿 {path} 对应的结果索引行号越界。")
    record = records[position]
    if int(entry["instance_id"]) != instance_id or any(
        record[key] != entry[key] for key in ("instance_id", "method", "seed")
    ):
        raise ValueError(f"前沿 {path} 的实例、算法、种子与结果索引不一致。")
    metadata_path = solution_metadata_path(solution, entry["run_id"])
    if metadata_path.exists():
        # 已有原始行快照不能被日志恢复绕过，用户修改过的目标行仍应拒绝。
        solution_record_location(root / "solutions", entry["run_id"])
    if run is None:
        log = root / "logs" / f"ins_{instance_id:02d}_{method.replace('-', '_')}_seed{entry['seed']}.log"
        metadata = read_log_metadata(log)
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not {"instance_id", "method", "seed", "Z1", "Z2"}.issubset(reader.fieldnames or []):
                raise ValueError(f"前沿 {path} 缺少完整原始目标或运行标识。")
            front = list(reader)
        result = {"rows": front, "metadata": metadata, "log": log, "run_id": entry["run_id"],
                  "metadata_path": None, "update_log": True, "root": root,
                  "row_start": 1, "row_count": len(front)}
        evidence = "matching_log"
    else:
        result = dict(run)
        metadata, front = dict(run["metadata"]), run["rows"]
        result["metadata"] = metadata
        evidence = "pareto_metadata"
    identities = [metadata[key] for key in ("pareto_run_id", "solution_run_id") if metadata.get(key)]
    if not identities or any(identity != entry["run_id"] for identity in identities):
        raise ValueError(f"前沿 {path} 的日志或证据已被其他运行覆盖，不能按种子猜测关联。")
    logged_signature = metadata.get("data_signature")
    if logged_signature is None and metadata.get("final_metric_config"):
        logged_signature = json.loads(metadata["final_metric_config"]).get("data_signature")
    if logged_signature != signature:
        raise ValueError(f"前沿 {path} 缺少与当前实例匹配的数据签名证据。")
    if any(str(metadata.get(key)) != entry[key] for key in ("instance_id", "method", "seed")):
        raise ValueError(f"前沿 {path} 的日志运行标识与索引不一致。")
    started = format_experiment_time(metadata.get("run_started_at"))
    if started == "NA" or started != entry["Experiment Time"] or (
        "Experiment Time" in record and record["Experiment Time"] != started
    ):
        raise ValueError(f"前沿 {path} 的实验开始时间无法与结果行核对。")
    gen = metadata.get("generations", metadata.get("iterations", metadata.get("gen")))
    if gen not in {None, "", "NA"} and entry["gen"] != "NA" and str(gen) != entry["gen"]:
        raise ValueError(f"前沿 {path} 的迭代次数与运行索引不一致。")
    if "gen" in record and record["gen"] != entry["gen"]:
        raise ValueError(f"前沿 {path} 的结果迭代次数已改变。")
    if any(None in row or any(value is None for value in row.values()) or any(
        row[key] != entry[key] for key in ("instance_id", "method", "seed")) for row in front):
        raise ValueError(f"前沿 {path} 的数据列不完整或混入了其他运行。")
    selected = tuple(format_csv_number(record[key]) for key in ("Z1", "Z2"))
    pairs = {tuple(format_csv_number(row[key]) for key in ("Z1", "Z2")) for row in front}
    if (front and selected not in pairs) or (not front and selected != ("NA", "NA")):
        raise ValueError(f"前沿 {path} 不包含结果行记录的折中目标，不能恢复评价。")
    metadata["data_signature"] = logged_signature
    result.update(solution_location=(solution, position, metadata_path), indexed_evidence_recovery=evidence)
    return result


def _read_front_runs(path: Path, instance_id: int, signature: str, *,
                     recover_indexed_logs: bool = False) -> list[dict[str, Any]]:
    """校验每次运行的数据来源，合并表按索引拆分，不按分钟或种子猜测分组。"""

    try:
        from .result_io import read_pareto_runs, pareto_metadata_path, solution_metadata_path, read_solution_index
    except ImportError:
        from result_io import read_pareto_runs, pareto_metadata_path, solution_metadata_path, read_solution_index
    try:
        runs = read_pareto_runs(path)
    except ValueError:
        if not recover_indexed_logs or pareto_metadata_path(path).exists():
            raise
        runs = [_recover_indexed_run(path, instance_id, signature)]
    for run in runs:
        if recover_indexed_logs and run["run_id"] is not None and not run.get("solution_location"):
            entry = next((item for item in read_solution_index(run["root"] / "solutions")
                          if item["run_id"] == run["run_id"]), None)
            if entry is not None and not solution_metadata_path(
                run["root"] / "solutions" / entry["solution_path"], run["run_id"]
            ).exists():
                run.update(_recover_indexed_run(path, instance_id, signature, run))
        rows, metadata = run["rows"], run["metadata"]
        logged_signature = metadata.get("data_signature")
        if logged_signature is None and metadata.get("final_metric_config"):
            logged_signature = json.loads(metadata["final_metric_config"]).get("data_signature")
        if rows and "data_signature" not in rows[0] and logged_signature is None:
            raise ValueError(f"前沿 {path} 缺少数据签名，请同时保留运行索引或对应日志。")
        if run["metadata_path"] is not None and logged_signature != signature:
            raise ValueError(f"预实验前沿 {path} 的实例或问题数据不匹配。")
        for row in rows:
            if int(row["instance_id"]) != instance_id or row.get("data_signature", logged_signature) != signature:
                raise ValueError(f"预实验前沿 {path} 的实例或问题数据不匹配。")
            if not row["method"] or not row["seed"] or not all(math.isfinite(float(row[name])) for name in ("Z1", "Z2")):
                raise ValueError(f"前沿 {path} 含有无效运行标识或非有限目标。")
        if len({(row["method"], row["seed"]) for row in rows}) > 1:
            raise ValueError(f"前沿 {path} 的单次运行混入了多个运行的记录。")
    return runs


def _read_front_rows(path: Path, instance_id: int, signature: str) -> list[dict[str, str]]:
    """校准使用全部运行的联合目标点，指标重评则使用 _read_front_runs 逐次计算。"""

    return [row for run in _read_front_runs(path, instance_id, signature) for row in run["rows"]]


def calibrate_hv_config(instance_id: int, data: Any, front_paths: Sequence[Path],
                        base_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """按同一算例的多次预实验前沿重建共同 HV 边界，不改 SP/GD、模型或原始目标。"""

    config = deepcopy(dict(base_config)) if base_config is not None else default_config(instance_id, data)
    validate_config(config, instance_id, data)
    paths = sorted({Path(path).resolve() for path in front_paths})
    rows = [row for path in paths for row in _read_front_rows(path, instance_id, config["data_signature"])]
    points = sorted({(1.0 - float(row["Z1"]), float(row["Z2"])) for row in rows})
    if not points:
        raise ValueError("预实验文件没有可行目标点，不能建立 HV 基准。")
    # 只取 Z2 的联合极值；[0,1] 仅声明第一维不缩放，不取 Z1 的样本极值。
    lower = [0.0, min(point[1] for point in points)]
    upper = [1.0, max(point[1] for point in points)]
    degenerate = [1] if upper[1] == lower[1] else []
    for axis in degenerate:
        upper[axis] = lower[axis] + 0.1 * max(abs(lower[axis]), 1.0)
    methods = sorted({row["method"] for row in rows})
    seeds = sorted({int(row["seed"]) for row in rows})
    config["hv"] = {
        "source": "pooled_front_extremes", "version": HV_PROTOCOL_VERSION,
        "objective_transform": ["1-Z1", "Z2"], "normalization": "z2_minmax", "lower": lower, "upper": upper,
        "reference_point": list(HV_REFERENCE_POINT), "reference_rule": "fixed_10_percent_normalized_margin",
        "degenerate_axes": degenerate, "calibration_points": len(points),
        "calibration_methods": methods, "calibration_seeds": seeds,
        "multi_method_multi_seed": len(methods) >= 2 and len(seeds) >= 2,
        "calibration_files": [str(path) for path in paths],
        "calibration_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    validate_config(config, instance_id, data)
    return config


def calibrate_config(instance_id: int, data: Any, front_paths: Sequence[Path],
                     ideal: Point | None = None) -> dict[str, Any]:
    """冻结多次预实验的联合极值和均值比；可手动提供独立求得的理想点。"""

    config = default_config(instance_id, data)
    paths = sorted({Path(path).resolve() for path in front_paths})
    rows = [row for path in paths for row in _read_front_rows(path, instance_id, config["data_signature"])]
    points = sorted({(float(row["Z1"]), float(row["Z2"])) for row in rows})
    if not points:
        raise ValueError("预实验文件没有可行目标点，不能生成 SP/GD 基准。")
    # 若某一列均值为零，均值比无法作为正比例尺，显式退回单位尺度避免丢失另一维。
    scale, mean_first, mean_cost = _mean_scale(points)
    observed = (max(z1 for z1, _ in points), min(z2 for _, z2 in points))
    chosen = tuple(ideal) if ideal is not None else observed
    scaled_points([chosen], scale)
    if chosen[0] < observed[0] - 1e-12 or chosen[1] > observed[1] + 1e-12:
        raise ValueError("指定理想点不能劣于预实验中已知的任一目标极值。")
    config.update(
        version="sp-gd-hv-pilot-v2", source="frozen_pilot_fronts", calibrated=True,
        scale=scale, ideal=list(chosen), ideal_source="manual" if ideal is not None else "empirical_pooled_extremes",
        scale_rule="pooled_mean_ratio" if mean_first > 0 and mean_cost > 0 else "degenerate_unit_scale",
        calibration_mean_1_minus_z1=mean_first, calibration_mean_z2=mean_cost,
        calibration_files=[str(path) for path in paths], calibration_points=len(points),
        calibration_methods=sorted({row["method"] for row in rows}),
        calibration_seeds=sorted({int(row["seed"]) for row in rows}),
    )
    return calibrate_hv_config(instance_id, data, paths, config)


def reevaluate_saved_results(front_paths: Sequence[Path], config: Mapping[str, Any], data: Any,
                             metric_names: Sequence[str] = METRIC_NAMES, *, dry_run: bool = False,
                             run_ids: Sequence[str] | None = None, recover_indexed_logs: bool = False) -> int:
    """重评对应实验行；同一算法表中的其他实例、种子及历史重复运行保持不变。"""

    try:
        from .result_io import METHODS, RESULT_COLUMNS, algorithm_csv, format_experiment_time, read_table, write_table, update_pareto_run_metadata, solution_record_location, solution_metadata_path, _write_json
    except ImportError:
        from result_io import METHODS, RESULT_COLUMNS, algorithm_csv, format_experiment_time, read_table, write_table, update_pareto_run_metadata, solution_record_location, solution_metadata_path, _write_json

    if not metric_names or any(name not in METRIC_NAMES for name in metric_names):
        raise ValueError("重评字段必须是 SP、GD、HV 的非空子集。")
    hv_only = tuple(metric_names) == ("HV",)
    validate_config(config, config["instance_id"], data)
    updates, tables, single_solutions = [], {}, set()
    runs = [(path, run) for path in sorted({Path(path).resolve() for path in front_paths})
            for run in _read_front_runs(path, config["instance_id"], config["data_signature"],
                                        recover_indexed_logs=recover_indexed_logs)]
    if run_ids is not None:
        requested = set(run_ids)
        runs = [(path, run) for path, run in runs if run["run_id"] in requested]
        if {run["run_id"] for _, run in runs} != requested:
            raise ValueError("指定的前沿运行编号不存在。")
    for path, run in runs:
        rows, metadata, root, log = run["rows"], run["metadata"], run["root"], run["log"]
        legacy = root / "solutions" / path.name
        identified = run.get("solution_location") or solution_record_location(
            root / "solutions", run["run_id"] or metadata.get("solution_run_id"))
        if identified is not None:
            solution, index, _ = identified
            single_solutions.add(solution)
            if solution not in tables:
                with solution.open(encoding="utf-8-sig", newline="") as file:
                    reader = csv.DictReader(file)
                    tables[solution] = (reader.fieldnames, list(reader))
        # 仍可重评尚未迁移的旧单次文件和算法汇总表。
        elif legacy.exists() and legacy.stem not in METHODS:
            solution = legacy
            if solution not in tables:
                with solution.open(encoding="utf-8-sig", newline="") as file:
                    reader = csv.DictReader(file)
                    headers, records = reader.fieldnames, list(reader)
                if len(records) != 1 or not headers:
                    raise ValueError(f"旧结果 {solution} 必须只有一条运行记录。")
                tables[solution] = (headers, records)
            index = 0
        else:
            method = rows[0]["method"] if rows else metadata.get("method")
            seed = rows[0]["seed"] if rows else str(metadata.get("seed"))
            solution = algorithm_csv(legacy, method)
            if solution not in tables:
                tables[solution] = (RESULT_COLUMNS, read_table(solution))
            records = tables[solution][1]
            candidates = [i for i, item in enumerate(records) if item["instance_id"] == str(config["instance_id"])
                          and item["method"] == method and item["seed"] == seed]
            identity_candidates = list(candidates)
            started_at = metadata.get("run_started_at")
            saved_row = metadata.get("solution_row")
            if saved_row:
                # CSV 可隐藏时间列，同一分钟也可重复运行；日志行号不依赖显示精度。
                candidates = [i for i in candidates if i == int(saved_row) - 1]
                # 用户整理汇总表后行号可能失效；只允许用唯一的同次运行时间重新定位。
                if not candidates and started_at not in {None, "", "NA", "None"}:
                    candidates = [i for i in identity_candidates if records[i].get(RESULT_COLUMNS[0]) not in {None, "", "NA"}
                                  and format_experiment_time(records[i][RESULT_COLUMNS[0]]) == format_experiment_time(started_at)]
            elif started_at and started_at not in {"NA", "None"}:
                exact = [i for i in candidates if records[i].get(RESULT_COLUMNS[0]) == started_at]
                if exact:
                    candidates = exact
                else:
                    dated = [i for i in candidates if records[i].get(RESULT_COLUMNS[0]) not in {None, "", "NA"}]
                    if dated:
                        candidates = [i for i in dated if format_experiment_time(records[i][RESULT_COLUMNS[0]])
                                      == format_experiment_time(started_at)]
                    if len(candidates) > 1:
                        raise ValueError(f"结果 {solution} 缺少日志行号且时间无法唯一定位，不能安全重评 {path.name}。")
            if not candidates:
                raise ValueError(f"结果 {solution} 中找不到前沿 {path.name} 对应的实验行。")
            if len(candidates) != 1:
                raise ValueError(f"结果 {solution} 无法唯一定位前沿 {path.name} 对应的实验行。")
            # 同名日志/前沿属于最近一次运行；更早的重复运行不使用新前沿重评。
            index = candidates[-1]
        headers, records = tables[solution]
        record = records[index]
        if (int(record["instance_id"]) != config["instance_id"]
            or (solution in single_solutions and (record["method"] != metadata["method"] or record["seed"] != str(metadata["seed"])))) or any(
            row["method"] != record["method"] or row["seed"] != record["seed"] for row in rows
        ):
            raise ValueError(f"结果 {solution} 与对应前沿的运行标识不一致。")
        run_status = record.get("status") or metadata.get("status")
        evaluations = [SimpleNamespace(z1=float(row["Z1"]), z2=float(row["Z2"]), plan={"feasible": True}) for row in rows]
        run_config = deepcopy(dict(config))
        if hv_only and metadata.get("final_metric_config"):
            # 历史运行可能采用不同的 SP/GD 配置；只替换其 HV，避免误改其他评价口径。
            run_config = json.loads(metadata["final_metric_config"])
            run_config["hv"], run_config["metrics"] = deepcopy(config["hv"]), list(METRIC_NAMES)
            validate_config(run_config, config["instance_id"], data)
        metrics, front = evaluate_front(evaluations, run_config)
        if solution in single_solutions or headers == RESULT_COLUMNS:
            record.update({key: "NA" if metrics[key] is None else metrics[key] for key in metric_names})
        elif hv_only:
            record["HV"] = "NA" if metrics["HV"] is None else metrics["HV"]
        else:
            removed = set(METRIC_NAMES) | {"SM"} | CSV_DIAGNOSTIC_FIELDS
            record = {name: record[name] for name in headers if name not in removed}
            record.update({key: "NA" if metrics[key] is None else metrics[key] for key in METRIC_NAMES})
            records[index] = record
            tables[solution] = (list(record), records)
        run_status = (run_status or "UNKNOWN_LEGACY_STATUS") if front else "NO_FEASIBLE_SOLUTION"
        updates.append((log, metrics, front, run_status, run_config, index + 1, run, solution))
    if dry_run:
        return len(updates)
    # 先校验全部输入再写入，每个算法表只写一次，防止同组多个前沿互相覆盖。
    for solution, (headers, records) in tables.items():
        if solution in single_solutions:
            _write_csv(solution, headers, records)
        elif headers == RESULT_COLUMNS and not hv_only:
            write_table(solution, records)
        else:
            # HV 专项重评不改变时间显示开关、列名或已有字符串精度。
            if hv_only and headers == RESULT_COLUMNS:
                with solution.open(encoding="utf-8-sig", newline="") as file:
                    original_headers = next(csv.reader(file))
                try:
                    from .result_io import COLUMN_ALIASES
                except ImportError:
                    from result_io import COLUMN_ALIASES
                output_rows = [{key: row.get(COLUMN_ALIASES.get(key, key), "NA") for key in original_headers}
                               for row in records]
                _write_csv(solution, original_headers, output_rows)
            else:
                _write_csv(solution, headers, records)
    for log, metrics, front, run_status, run_config, solution_row, run, solution in updates:
        if solution in single_solutions and solution_metadata_path(
            solution, run["run_id"] or run["metadata"].get("solution_run_id")
        ).exists():
            metadata_path = solution_metadata_path(solution, run["run_id"] or run["metadata"].get("solution_run_id"))
            item = json.loads(metadata_path.read_text(encoding="utf-8"))
            item["metadata"].update({**metrics, "status": run_status,
                "final_metric_config": json.dumps(run_config, ensure_ascii=False, allow_nan=False)})
            _write_json(metadata_path, item)
        if run["metadata_path"] is not None:
            update_pareto_run_metadata(run["metadata_path"], run["run_id"], {
                **metrics, "status": run_status, "solution_row": solution_row,
                "final_metric_config": json.dumps(run_config, ensure_ascii=False, allow_nan=False)})
        if not run["update_log"]:
            continue
        log.parent.mkdir(parents=True, exist_ok=True)
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        replaced = {"HV", "SM", "SP", "GD", "pareto_size", "metric_config_id", "metric_status", "status",
                    "final_metric_config", "metric_reevaluated", "metric_reevaluated_fields", "solution_row", "sp_scale", "sp_scale_source"}
        if hv_only:
            replaced -= {"SP", "GD", "SM", "sp_scale", "sp_scale_source"}
        lines = [line for line in lines if line.partition("=")[0] not in replaced]
        lines.extend(f"{key}={value}" for key, value in metrics.items() if key not in METRIC_NAMES or key in metric_names)
        lines.append(f"status={run_status}")
        lines.append(f"solution_row={solution_row}")
        if front and not hv_only:
            lines += [f"sp_scale={spacing_scale(front, config)}",
                      "sp_scale_source=" + ("current_front_mean" if config.get("scale") is None else "fixed_config")]
        lines += ["metric_reevaluated=true", "metric_reevaluated_fields=" + ",".join(metric_names),
                  "final_metric_config=" + json.dumps(run_config, ensure_ascii=False, allow_nan=False)]
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(updates)


def _write_csv(path: Path, headers: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    """原子替换评价表；沿用统一截断格式，重评后也不输出超过六位小数。"""

    try:
        from .result_io import format_csv_row
    except ImportError:
        from result_io import format_csv_row

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
                                         prefix=path.stem + "_", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()
            writer.writerows(format_csv_row(row) for row in rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def refresh_project_hv(project_root: str | Path, config_dir: str | Path | None = None,
                       reference_point: Point | None = None) -> dict[str, Any]:
    """纳入全部现存前沿更新共同 Z2 边界，备份并只重评 HV；无法重建的旧值置 NA。"""

    try:
        from .model import data_loader
        from .result_io import solution_files
    except ImportError:
        from model import data_loader
        from result_io import solution_files
    root = Path(project_root).resolve()
    directory = Path(config_dir).resolve() if config_dir is not None else root / "data" / METRIC_CONFIG_DIR
    if reference_point is not None and (len(reference_point) != 2 or any(
        not math.isfinite(value) or value <= 1.0 for value in reference_point
    )):
        raise ValueError("HV 参考点必须包含两个严格大于 1 的有限数值。")
    paths = sorted(set((root / "results/pareto").glob("ins_*.csv"))
                   | set((root / "results/pareto").glob("ins_*/*.csv"))
                   | set((root / "results/pareto").glob("ins_*/*/*.csv")))
    groups, rejected = {}, []
    for path in paths:
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            if not rows:
                raise ValueError("空前沿没有校准信息。")
            instance = int(rows[0]["instance_id"])
            data = data_loader(root / f"data/instances/ins_{instance:02d}.json")
            _read_front_rows(path, instance, data_signature(data))
            groups.setdefault(instance, []).append(path)
        except (ValueError, KeyError, OSError) as error:
            rejected.append({"front": str(path), "reason": str(error)})
    if not groups:
        raise ValueError("没有与当前实例数据匹配的非空前沿，未修改任何结果。")
    configs = {}
    for instance, fronts in groups.items():
        data = data_loader(root / f"data/instances/ins_{instance:02d}.json")
        path = directory / f"ins_{instance:02d}.json"
        base = load_or_create_config(path, instance, data)
        # 每次批量更新都纳入新增算法、种子和前沿，同一算例的历史 HV 一起重算。
        configs[instance] = calibrate_hv_config(instance, data, fronts, base)
    if reference_point is not None:
        # 暂无前沿的算例仅更新参考点；有前沿的算例已用当前完整数据重建共同边界。
        for path in sorted(directory.glob("ins_*.json")):
            instance = int(path.stem.removeprefix("ins_"))
            if instance not in configs:
                data = data_loader(root / f"data/instances/ins_{instance:02d}.json")
                configs[instance] = load_or_create_config(path, instance, data)
        for config in configs.values():
            config["hv"]["reference_point"] = list(reference_point)
            config["hv"]["reference_rule"] = (
                "fixed_10_percent_normalized_margin" if tuple(reference_point) == HV_REFERENCE_POINT else "explicit_fixed_reference")
    sources = sorted(set(paths) | set(solution_files(root / "results/solutions"))
                     | set((root / "results/solutions").glob("index.csv"))
                     | set((root / "results/logs").glob("*.log")) | set(directory.glob("*.json"))
                     | set((root / "results/pareto_metadata").rglob("*.json"))
                     | set((root / "results/solution_metadata").rglob("*.json")))
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    backup = root / "results/hv_recalibration" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True, exist_ok=False)
    for path in sources:
        relative = path.relative_to(root) if path.is_relative_to(root) else Path("external_config") / path.name
        target = backup / "backup" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
        raise ValueError(f"备份期间实验文件发生变化，已停止修改；备份位于 {backup}。")
    directory.mkdir(parents=True, exist_ok=True)
    for instance, config in configs.items():
        path = directory / f"ins_{instance:02d}.json"
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    # 避免同一张表同时残留旧物理界 HV 和新经验界 HV；精确法完全不动。
    invalidated = 0
    for path in solution_files(root / "results/solutions"):
        if path.stem == "exact" or path.parent.name == "exact":
            continue
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers, records = reader.fieldnames, list(reader)
        if not headers or "HV" not in headers:
            continue
        for record in records:
            invalidated += record["HV"] not in {"", "NA"}
            record["HV"] = "NA"
        _write_csv(path, headers, records)
    report = {"backup": str(backup / "backup"), "config_directory": str(directory),
              "instances": [], "updated_fronts": 0, "invalidated_old_values": invalidated,
              "unmatched_fronts": [], "rejected_fronts": rejected,
              "reference_point_override": list(reference_point) if reference_point is not None else None}
    front_metrics = []
    for instance, fronts in sorted(groups.items()):
        data = data_loader(root / f"data/instances/ins_{instance:02d}.json")
        config = configs[instance]
        eligible = []
        runs = [(path, run) for path in fronts for run in _read_front_runs(path, instance, config["data_signature"])]
        for path, run in runs:
            rows = run["rows"]
            values = [SimpleNamespace(z1=float(row["Z1"]), z2=float(row["Z2"]), plan={"feasible": True}) for row in rows]
            metrics, _ = evaluate_front(values, config)
            record = {"instance_id": instance, "method": run["metadata"].get("method") or rows[0]["method"],
                      "seed": run["metadata"].get("seed") if not rows else rows[0]["seed"],
                      "run_id": run["run_id"], "front": str(path), "HV": metrics["HV"], "summary_updated": False}
            selected_ids = [run["run_id"]] if run["run_id"] is not None else None
            try:
                reevaluate_saved_results([path], config, data, ("HV",), dry_run=True, run_ids=selected_ids)
                eligible.append((path, selected_ids))
                record["summary_updated"] = True
            except ValueError as error:
                report["unmatched_fronts"].append({"front": str(path), "run_id": run["run_id"], "reason": str(error)})
            front_metrics.append(record)
        report["updated_fronts"] += sum(reevaluate_saved_results([path], config, data, ("HV",), run_ids=ids)
                                         for path, ids in eligible)
        report["instances"].append({"instance_id": instance, "fronts": len(runs), "updated": len(eligible),
                                    "hv": config["hv"]})
    _write_csv(backup / "front_metrics.csv", ["instance_id", "method", "seed", "run_id", "front", "HV", "summary_updated"], front_metrics)
    report["front_metrics"] = str(backup / "front_metrics.csv")
    report["unreconstructed_rows"] = []
    for path in solution_files(root / "results/solutions"):
        if path.stem == "exact" or path.parent.name == "exact":
            continue
        with path.open(encoding="utf-8-sig", newline="") as file:
            for index, row in enumerate(csv.DictReader(file), 1):
                if row.get("HV") in {None, "", "NA"}:
                    report["unreconstructed_rows"].append({"table": str(path), "row": index,
                                                           "instance_id": row.get("instance_id"),
                                                           "method": row.get("method"), "seed": row.get("seed")})
    report["report_path"] = str(backup / "report.json")
    Path(report["report_path"]).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def freeze_project_hv(project_root: str | Path, config_dir: str | Path | None = None,
                      reference_point: Point | None = None) -> dict[str, Any]:
    """兼容旧调用入口，现同样纳入新增前沿更新边界，不再冻结。"""

    return refresh_project_hv(project_root, config_dir, reference_point)


def build_reference_config(instance_id: int, data: Any, front_paths: Sequence[Path]) -> dict[str, Any]:
    """合并指定算法的 seed=1 运行，去重并按 Z1 最大、Z2 最小筛选经验参考前沿。"""

    config = default_config(instance_id, data)
    rows, sources, identities = [], set(), []
    for path in sorted({Path(path).resolve() for path in front_paths}):
        for run in _read_front_runs(path, instance_id, config["data_signature"]):
            metadata, records = run["metadata"], run["rows"]
            method = records[0]["method"] if records else metadata.get("method")
            seed = records[0]["seed"] if records else metadata.get("seed")
            if method in REFERENCE_METHODS and str(seed) == str(REFERENCE_SEED) and records:
                rows.extend(records)
                sources.add(path)
                identities.append(run["run_id"])
    methods = {row["method"] for row in rows}
    missing = sorted(set(REFERENCE_METHODS) - methods)
    if missing:
        raise ValueError("缺少非空且数据匹配的 seed=1 前沿：" + ", ".join(missing))
    points = sorted({(float(row["Z1"]), float(row["Z2"])) for row in rows})
    reference = nondominated_points(SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in points)
    scale, mean_first, mean_cost = _mean_scale(reference)
    files = [str(path) for path in sorted(sources)]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(sources)}
    config.update(
        version="sp-gd-hv-seed1-reference-v1", source="pooled_seed1_reference_front", calibrated=True,
        gd_distance=REFERENCE_GD_DISTANCE, reference_front=[list(point) for point in reference],
        reference_front_seed=REFERENCE_SEED, reference_front_size=len(reference),
        scale=scale, ideal=None, ideal_source=None,
        scale_rule="reference_front_mean_ratio" if mean_first > 0 and mean_cost > 0 else "degenerate_unit_scale",
        calibration_mean_1_minus_z1=mean_first, calibration_mean_z2=mean_cost,
        calibration_files=files, calibration_sha256=hashes, calibration_run_ids=identities,
        calibration_methods=sorted(methods), calibration_seeds=[REFERENCE_SEED], calibration_points=len(points),
    )
    # HV 仍只归一化 Z2；取 seed=1 全部输入点的极值，避免全局筛选丢掉较差端点。
    low, high = min(z2 for _, z2 in points), max(z2 for _, z2 in points)
    degenerate = high == low
    if degenerate:
        high = low + 0.1 * max(abs(low), 1.0)
    config["hv"] = {
        "source": "seed1_pooled_front_extremes", "version": HV_PROTOCOL_VERSION,
        "objective_transform": ["1-Z1", "Z2"], "normalization": "z2_minmax",
        "lower": [0.0, low], "upper": [1.0, high], "reference_point": list(HV_REFERENCE_POINT),
        "reference_rule": "fixed_10_percent_normalized_margin", "degenerate_axes": [1] if degenerate else [],
        "calibration_points": len(points), "calibration_methods": sorted(methods),
        "calibration_seeds": [REFERENCE_SEED], "multi_method_multi_seed": False,
        "calibration_files": files, "calibration_sha256": hashes,
    }
    validate_config(config, instance_id, data)
    return config


def refresh_reference_fronts(project_root: str | Path, config_dir: str | Path | None = None,
                             instance_id: int | None = None, *, rebuild_reference: bool = True) -> dict[str, Any]:
    """构建或复用 seed=1 基准，备份后重评同实例全部可恢复运行；复用模式不改变基准。"""

    try:
        from .model import data_loader
        from .result_io import solution_files, solution_record_location, _write_json
    except ImportError:
        from model import data_loader
        from result_io import solution_files, solution_record_location, _write_json
    root = Path(project_root).resolve()
    directory = Path(config_dir).resolve() if config_dir is not None else root / "data" / METRIC_CONFIG_DIR
    paths = sorted(set((root / "results/pareto").glob("ins_*.csv"))
                   | set((root / "results/pareto").glob("ins_*/*.csv"))
                   | set((root / "results/pareto").glob("ins_*/*/*.csv")))
    report = {"operation": "build_reference_fronts" if rebuild_reference else "evaluate_all_seeds",
              "reference_seed": REFERENCE_SEED, "reference_methods": list(REFERENCE_METHODS),
              "instances": [], "skipped_instances": [], "rejected_fronts": [], "unmatched_fronts": [],
              "updated_fronts": 0, "invalidated_rows": 0, "target_rows": 0, "unreconstructed_rows": 0,
              "indexed_evidence_recoveries": 0, "backup": None, "report_path": None}
    groups, data_by_instance = {}, {}
    # 一次读取每个前沿；实例和数据签名按实例复用，避免重复加载同一模型。
    for path in paths:
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            if rows:
                instance = int(rows[0]["instance_id"])
            else:
                instance = int(path.parents[1].name.removeprefix("ins_"))
            if instance_id is not None and instance != instance_id:
                continue
            if instance not in data_by_instance:
                data = data_loader(root / f"data/instances/ins_{instance:02d}.json")
                data_by_instance[instance] = data, data_signature(data)
            data, signature = data_by_instance[instance]
            runs = _read_front_runs(path, instance, signature, recover_indexed_logs=not rebuild_reference)
            groups.setdefault(instance, []).extend((path, run) for run in runs)
        except (ValueError, KeyError, OSError) as error:
            report["rejected_fronts"].append({"front": str(path), "reason": str(error)})
    candidates = [instance_id] if instance_id is not None else sorted({
        int(path.stem.removeprefix("ins_")) for path in (root / "data/instances").glob("ins_*.json")})
    configs, eligible = {}, {}
    for instance in candidates:
        runs = groups.get(instance, [])
        if rebuild_reference:
            found = {run["rows"][0]["method"] for _, run in runs if run["rows"]
                     and run["rows"][0]["seed"] == str(REFERENCE_SEED)}
            missing = sorted(set(REFERENCE_METHODS) - found)
            if missing:
                report["skipped_instances"].append({"instance_id": instance, "missing_methods": missing})
                continue
            data, _ = data_by_instance[instance]
            reference_sources = sorted({path for path, run in runs if run["rows"]
                                        and run["rows"][0]["method"] in REFERENCE_METHODS
                                        and run["rows"][0]["seed"] == str(REFERENCE_SEED)})
            config = build_reference_config(instance, data, reference_sources)
            config["reference_front_path"] = str(root / f"results/reference_pareto/ins_{instance:02d}.csv")
        else:
            try:
                path = directory / f"ins_{instance:02d}.json"
                if not path.is_file():
                    raise ValueError("尚未建立 seed=1 参考基准，请先运行 --build-reference-fronts。")
                if instance not in data_by_instance:
                    data = data_loader(root / f"data/instances/ins_{instance:02d}.json")
                    data_by_instance[instance] = data, data_signature(data)
                data, _ = data_by_instance[instance]
                config = load_or_create_config(path, instance, data)
                if (config.get("gd_distance") != REFERENCE_GD_DISTANCE
                        or config.get("reference_front_seed") != REFERENCE_SEED
                        or set(config.get("calibration_methods", [])) not in (
                            set(REFERENCE_METHODS), {"rlhha", "mopso", "moead", "nsga2"},
                            {"improve-rlhha", "mopso", "moead", "nsga2"})
                        or config.get("calibration_seeds") != [REFERENCE_SEED]):
                    raise ValueError("现有配置不是受支持的 seed=1 参考前沿，不能作为全种子比较基准。")
            except (ValueError, KeyError, OSError) as error:
                report["skipped_instances"].append({"instance_id": instance, "reason": str(error)})
                continue
        configs[instance] = config
        # 先检查结果定位；有完整元数据时继续校验原始行快照，不用单个折中点冒充解集。
        eligible[instance] = []
        for path, run in runs:
            ids = [run["run_id"]] if run["run_id"] is not None else None
            try:
                if run.get("solution_location") is not None:
                    pass
                elif run["run_id"] is not None:
                    if solution_record_location(root / "results/solutions", run["run_id"]) is None:
                        raise ValueError("缺少对应的运行结果索引。")
                else:
                    reevaluate_saved_results([path], config, data, dry_run=True,
                                             recover_indexed_logs=not rebuild_reference)
                eligible[instance].append((path, ids))
                report["indexed_evidence_recoveries"] += bool(run.get("indexed_evidence_recovery"))
            except (ValueError, KeyError, OSError) as error:
                report["unmatched_fronts"].append({"front": str(path), "run_id": run["run_id"], "reason": str(error)})
        identified = [(path, ids) for path, ids in eligible[instance] if ids is not None]
        if identified:
            reevaluate_saved_results(sorted({path for path, _ in identified}), config, data, dry_run=True,
                                     run_ids=[identity for _, ids in identified for identity in ids],
                                     recover_indexed_logs=not rebuild_reference)
    if not configs:
        return report
    tables = {}
    for path in solution_files(root / "results/solutions"):
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers, rows = reader.fieldnames, list(reader)
        if any(row.get("method") != "exact" and int(row["instance_id"]) in configs for row in rows):
            tables[path] = headers, rows
    sources = set(tables)
    sources.update(directory / f"ins_{instance:02d}.json" for instance in configs)
    sources.update(Path(config["reference_front_path"]) for config in configs.values() if config.get("reference_front_path"))
    sources.update(path for instance in configs for path, _ in groups[instance])
    for instance in configs:
        for _, run in groups[instance]:
            if run["metadata_path"] is not None:
                sources.add(run["metadata_path"])
            if run["update_log"]:
                sources.add(run["log"])
    sources.update((root / "results/solution_metadata").rglob("*.json"))
    sources.update((root / "results/solutions").glob("index.csv"))
    sources.update((root / "results/pareto").glob("index.csv"))
    sources = {path for path in sources if path.exists()}
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    backup = root / "results/reference_recalibration" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for path in sorted(sources):
        relative = path.relative_to(root) if path.is_relative_to(root) else Path("external_config") / path.name
        target = backup / "backup" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != hashes[path]:
            raise ValueError(f"参考前沿更新的备份校验失败：{path}")
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
        raise ValueError(f"备份期间实验文件发生变化，已停止重评：{backup}")
    # 重建基准时清除旧口径；仅复用时不改动无法重评的行，也不覆盖既有参考前沿和尺度。
    for path, (headers, rows) in tables.items():
        for row in rows:
            if row.get("method") != "exact" and int(row["instance_id"]) in configs:
                report["target_rows"] += 1
                if rebuild_reference:
                    row.update({name: "NA" for name in METRIC_NAMES})
                    report["invalidated_rows"] += 1
        if rebuild_reference:
            _write_csv(path, headers, rows)
    for instance, config in sorted(configs.items()):
        if rebuild_reference:
            _write_json(directory / f"ins_{instance:02d}.json", config)
            _write_csv(Path(config["reference_front_path"]), ["Z1", "Z2"],
                       [{"Z1": z1, "Z2": z2} for z1, z2 in config["reference_front"]])
        data, _ = data_by_instance[instance]
        identified = [(path, ids) for path, ids in eligible[instance] if ids is not None]
        updated = 0
        if identified:
            updated += reevaluate_saved_results(sorted({path for path, _ in identified}), config, data,
                                                run_ids=[identity for _, ids in identified for identity in ids],
                                                recover_indexed_logs=not rebuild_reference)
        for path, ids in eligible[instance]:
            if ids is None:
                updated += reevaluate_saved_results([path], config, data, recover_indexed_logs=not rebuild_reference)
        seeds = {}
        eligible_ids = {identity for _, ids in eligible[instance] if ids is not None for identity in ids}
        for _, run in groups[instance]:
            if run["run_id"] in eligible_ids:
                seeds.setdefault(run["metadata"]["method"], set()).add(int(run["metadata"]["seed"]))
        report["updated_fronts"] += updated
        report["instances"].append({"instance_id": instance, "reference_points": len(config["reference_front"]),
                                    "reference_files": config.get("calibration_files", []), "updated": updated,
                                    "scale": config["scale"], "hv": config["hv"],
                                    "evaluated_seeds": {method: sorted(values) for method, values in sorted(seeds.items())}})
    report["backup"] = str(backup / "backup")
    report["unreconstructed_rows"] = report["target_rows"] - report["updated_fronts"]
    report["report_path"] = str(backup / "report.json")
    _write_json(Path(report["report_path"]), report)
    return report


def evaluate_all_seeds(project_root: str | Path, config_dir: str | Path | None = None,
                       instance_id: int | None = None) -> dict[str, Any]:
    """复用每个实例既有的 seed=1 基准，评价同实例所有种子，不让待评解进入基准。"""

    return refresh_reference_fronts(project_root, config_dir, instance_id, rebuild_reference=False)


def main() -> int:
    """更新共同基准或加载已有基准，可选择在不求解的情况下重评结果。"""

    parser = argparse.ArgumentParser(description="统一评价 SP/GD/HV，可更新共同基准并重评历史结果")
    parser.add_argument("--instance", type=int)
    parser.add_argument("--fronts", nargs="+", help="完整前沿 CSV 路径，可使用通配符")
    parser.add_argument("--build-reference-fronts", "--build-reference-front", dest="build_reference", action="store_true",
                        help="合并五算法 seed=1 的非支配解建立参考前沿，备份并统一重评 SP/GD/HV；可配 --instance")
    parser.add_argument("--evaluate-all-seeds", "--reevaluate-all-seeds", dest="evaluate_seeds", action="store_true",
                        help="复用各实例已保存的 seed=1 基准，备份后评价同实例所有 seed，不重建参考前沿")
    parser.add_argument("--refresh-hv", "--freeze-hv", dest="refresh_hv", action="store_true",
                        help="纳入全部现存前沿，更新各算例共同 Z2 边界，备份并只重评 HV；兼容旧 --freeze-hv")
    parser.add_argument("--metric-config-dir", type=Path, help="批量 HV 或参考前沿操作的配置目录；默认更新现有配置")
    parser.add_argument("--hv-reference", nargs=2, type=float, metavar=("R1", "R2"),
                        help="与 --refresh-hv 同用，显式指定共同参考点，同时更新边界并重评 HV")
    parser.add_argument("--hv-only", action="store_true", help="单算例仅校准或重评 HV，不改 SP/GD")
    parser.add_argument("--base-config", type=Path, help="--output --hv-only 时保留该配置的 SP/GD 设置")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="新建基准路径，拒绝覆盖已有配置")
    group.add_argument("--config", type=Path, help="使用已有评价基准，需同时指定 --reevaluate")
    parser.add_argument("--ideal-z1", type=float, help="手动指定原始坐标下的理想 Z1，必须与 --ideal-z2 同用")
    parser.add_argument("--ideal-z2", type=float, help="手动指定原始坐标下的理想 Z2")
    parser.add_argument("--reevaluate", action="store_true", help="根据完整前沿重算对应结果 CSV，不重新求解")
    args = parser.parse_args()
    if args.build_reference or args.evaluate_seeds:
        if (args.build_reference and args.evaluate_seeds) or any((args.refresh_hv, args.fronts, args.output, args.config, args.hv_only, args.base_config,
                args.ideal_z1 is not None, args.ideal_z2 is not None, args.reevaluate, args.hv_reference is not None)):
            parser.error("参考前沿构建与全种子评价不能同时执行，且仅可与 --instance、--metric-config-dir 同用。")
        operation = evaluate_all_seeds if args.evaluate_seeds else refresh_reference_fronts
        report = operation(Path(__file__).resolve().parents[1], args.metric_config_dir, args.instance)
        verb = "复用" if args.evaluate_seeds else "建立"
        print(f"已{verb} {len(report['instances'])} 个算例的 seed=1 参考前沿，重评 {report['updated_fronts']} 组 SP/GD/HV。")
        print(f"跳过算例 {len(report['skipped_instances'])} 个；无法读取的前沿 {len(report['rejected_fronts'])} 个。")
        if args.evaluate_seeds:
            print(f"经索引与原始运行证据恢复 {report['indexed_evidence_recoveries']} 次旧实验；参考前沿、尺度和 HV 边界不变。")
        for item in report["skipped_instances"]:
            message = ("缺少 seed=1：" + ", ".join(item["missing_methods"])) if "missing_methods" in item else item["reason"]
            print(f"ins_{item['instance_id']:02d}：{message}")
        if report["report_path"]:
            print(f"备份与报告：{report['report_path']}")
        return 0
    if args.refresh_hv:
        if any((args.instance is not None, args.fronts, args.output, args.config, args.hv_only,
                args.base_config, args.ideal_z1 is not None, args.ideal_z2 is not None, args.reevaluate)):
            parser.error("--refresh-hv 仅可与 --metric-config-dir、--hv-reference 同用。")
        reference = tuple(args.hv_reference) if args.hv_reference is not None else None
        report = refresh_project_hv(Path(__file__).resolve().parents[1], args.metric_config_dir, reference)
        print(f"已更新 {len(report['instances'])} 个算例的共同 Z2 边界，重评 {report['updated_fronts']} 个前沿对应的汇总行。")
        print(f"无法匹配的前沿 {len(report['unmatched_fronts'])} 个；未知旧 HV 已置 NA。")
        print(f"备份与报告：{report['report_path']}")
        return 0
    if args.instance is None or not args.fronts:
        parser.error("请指定 --instance 和 --fronts，或使用 --refresh-hv、--build-reference-fronts、--evaluate-all-seeds。")
    if args.metric_config_dir is not None:
        parser.error("--metric-config-dir 仅用于 --refresh-hv、--build-reference-fronts 或 --evaluate-all-seeds。")
    if args.hv_reference is not None:
        parser.error("--hv-reference 仅用于 --refresh-hv。")
    if args.base_config is not None and not (args.output and args.hv_only):
        parser.error("--base-config 仅用于 --output --hv-only。")
    if args.hv_only and args.ideal_z1 is not None:
        parser.error("--hv-only 不改写 GD 理想点。")
    if (args.ideal_z1 is None) != (args.ideal_z2 is None):
        parser.error("--ideal-z1 和 --ideal-z2 必须同时提供。")
    if args.output is None and args.config is None and not args.reevaluate:
        parser.error("请指定 --output 创建基准，或使用 --reevaluate 重评已有结果。")
    if args.ideal_z1 is not None and args.output is None:
        parser.error("手动指定理想点需要同时提供 --output。")
    if args.config is not None and (not args.reevaluate or args.ideal_z1 is not None):
        parser.error("--config 仅用于 --reevaluate，不允许同时改写理想点。")
    paths = sorted({Path(path) for pattern in args.fronts for path in glob.glob(pattern)})
    if not paths:
        parser.error("--fronts 没有匹配到文件。")
    try:
        from .model import data_loader
    except ImportError:
        from model import data_loader
    data = data_loader(Path(__file__).resolve().parents[1] / f"data/instances/ins_{args.instance:02d}.json")
    if args.output is not None:
        ideal = None if args.ideal_z1 is None else (args.ideal_z1, args.ideal_z2)
        if args.hv_only:
            base_path = args.base_config if args.base_config is not None else (
                Path(__file__).resolve().parents[1] / "data" / METRIC_CONFIG_DIR / f"ins_{args.instance:02d}.json")
            if args.base_config is not None and not base_path.is_file():
                parser.error("--base-config 指定的文件不存在。")
            config = calibrate_hv_config(args.instance, data, paths, load_or_create_config(base_path, args.instance, data))
        else:
            config = calibrate_config(args.instance, data, paths, ideal)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(config, file, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"固定 SP/GD/HV 基准已保存：{args.output}")
        print(f"HV 固定边界={config['hv']['lower']} 至 {config['hv']['upper']}，参考点={config['hv']['reference_point']}")
        if not config["hv"]["multi_method_multi_seed"]:
            print("提示：预实验尚未覆盖多个方法或多个种子，正式比较前建议补齐后建立新版本基准。")
    else:
        if args.config is not None and not args.config.is_file():
            parser.error("--config 指定的基准文件不存在。")
        config_path = args.config if args.config is not None else (
            Path(__file__).resolve().parents[1] / "data" / METRIC_CONFIG_DIR / f"ins_{args.instance:02d}.json")
        config = load_or_create_config(config_path, args.instance, data)
        if not config["calibrated"]:
            print("GD 理想点尚未校准：独立重算 SP/HV；GD 保持 NA，不会临时估计理想点。")
    if args.reevaluate:
        count = reevaluate_saved_results(paths, config, data, ("HV",) if args.hv_only else METRIC_NAMES)
        print(f"已重评 {count} 个结果 CSV，原始目标、种子、运行时间和完整前沿均保持不变。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
