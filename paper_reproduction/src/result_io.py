"""统一处理结果表读写、历史迁移、种子计时和结果保存，不导入任何搜索算法。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from decimal import Decimal, ROUND_DOWN, localcontext
import hashlib
import inspect
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4


DEFAULT_SEED = 2026
CSV_DECIMAL_PLACES = 6
# True：CSV 显示实验开始时间；
# False：CSV 省略整列。日志始终保留完整时间。
SHOW_EXPERIMENT_TIME = True

# 单次结果的字段、方法名及兼容旧表的文件读写。
RESULT_COLUMNS = ["Experiment Time", "instance_id", "method", "seed", "Z1", "Z2", "SP", "GD", "HV", "CPU/s"]
PARETO_COLUMNS = ["Experiment Time", "instance_id", "method", "seed", "Z1", "Z2"]
PARETO_INDEX_COLUMNS = ["run_id", "Experiment Time", "instance_id", "method", "seed", "gen", "pareto_path"]
SOLUTION_INDEX_COLUMNS = ["run_id", "Experiment Time", "instance_id", "method", "seed", "gen", "solution_path", "solution_row", "pareto_path"]
# 只有精确法额外保存独立求解的线性化目标值，位于原始 Z1 后。
EXACT_RESULT_COLUMNS = [*RESULT_COLUMNS[:5], "Z1_PRIME", *RESULT_COLUMNS[5:]]
GROUPED_RESULT_COLUMNS = [*RESULT_COLUMNS[:4], "gen", *RESULT_COLUMNS[4:]]
GROUPED_EXACT_RESULT_COLUMNS = [*GROUPED_RESULT_COLUMNS[:6], "Z1_PRIME", *GROUPED_RESULT_COLUMNS[6:]]
COLUMN_ALIASES = {"运行时间": "Experiment Time", "CPU时间(秒)": "CPU/s", "Z1_prime": "Z1_PRIME"}
# 历史 improve-rlhha 必须保持独立标识，不得在读取旧结果时静默改为 rlhha。
METHODS = {"exact", "cpt-qlmopso", "mopso", "qlmopso", "moead", "nsga2", "rlhha", "improve-rlhha"}


def format_csv_number(value: Any) -> Any:
    """仅在写出 CSV 时向零截断，最多保留六位小数，不改变求解计算精度。"""

    text = str(value)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return value
    if not any(char in text for char in ".eE"):
        return value
    number = Decimal(text)
    with localcontext() as context:
        context.prec = max(28, len(number.as_tuple().digits) + CSV_DECIMAL_PLACES,
                           number.adjusted() + CSV_DECIMAL_PLACES + 2)
        truncated = number.quantize(Decimal(1).scaleb(-CSV_DECIMAL_PLACES), rounding=ROUND_DOWN)
    return format(truncated, "f").rstrip("0").rstrip(".") if truncated else "0"


def format_csv_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """运行编号和数据签名是文本标识，即使外观类似科学计数法也不能改写。"""

    return {key: value if key in {"run_id", "data_signature"} else format_csv_number(value)
            for key, value in row.items()}


def canonical_method(method: str) -> str:
    """将命令行别名统一为文件名所用的方法名，避免 MOEA/D 的斜杠。"""

    method = {"naga2": "nsga2", "improve_rlhha": "improve-rlhha", "cpt_qlmopso": "cpt-qlmopso"}.get(method, method)
    if method not in METHODS:
        raise ValueError(f"未知求解方法：{method}")
    return method


def algorithm_csv(solution_path: str | Path, method: str) -> Path:
    """仅用于兼容旧算法汇总表；新实验不再写入此路径。"""

    return Path(solution_path).parent / f"{canonical_method(method)}.csv"


def is_grouped_solution(path: Path) -> bool:
    return re.fullmatch(r"ins_\d+", path.parent.name) is not None and path.stem in METHODS


def solution_metadata_path(path: Path, run_id: str | None = None) -> Path:
    """聚合表按运行编号保存独立元数据，旧单次文件仍按原相对路径读取。"""

    path = Path(path).resolve()
    if is_grouped_solution(path):
        if run_id is None:
            raise ValueError("实例算法表的运行元数据必须指定 run_id。")
        return path.parents[1].parent / "solution_metadata" / path.parent.name / path.stem / f"{run_id}.json"
    directory = path.parents[2]
    return directory.parent / "solution_metadata" / path.relative_to(directory).with_suffix(".json")


def solution_files(directory: Path) -> list[Path]:
    """只列出结果 CSV，排除索引和目录外的备份，兼容旧平铺结果。"""

    directory = Path(directory)
    return sorted({path for path in directory.glob("*.csv") if path.name != "index.csv"}
                  | set(directory.glob("ins_*/*.csv")) | set(directory.glob("ins_*/*/*.csv")))


def read_solution_index(directory: Path) -> list[dict[str, str]]:
    """读取按运行编号登记的结果索引，拒绝重复编号和越界路径。"""

    directory = Path(directory).resolve()
    path = directory / "index.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames not in (SOLUTION_INDEX_COLUMNS, [key for key in SOLUTION_INDEX_COLUMNS if key != "solution_row"]):
            raise ValueError(f"结果索引表头不匹配：{path}")
        rows = list(reader)
    for row in rows:
        row.setdefault("solution_row", "1")
        if not row["solution_row"].isdigit() or int(row["solution_row"]) < 1:
            raise ValueError(f"结果索引行号无效：{path}")
    if len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError(f"结果索引包含重复运行编号：{path}")
    # 全种子重评会反复读取索引，同一算法表只需检查一次解析后的路径。
    if any(not (directory / path).resolve().is_relative_to(directory) for path in {row["solution_path"] for row in rows}):
        raise ValueError(f"结果索引路径超出 solutions 目录：{path}")
    return rows


def solution_record_location(directory: Path, run_id: str | None) -> tuple[Path, int, Path] | None:
    """按运行编号定位文件及数据行，并校验不应由指标重评改变的原始信息。"""

    entry = next((row for row in read_solution_index(directory) if row["run_id"] == run_id), None)
    if entry is None:
        return None
    path = (Path(directory) / entry["solution_path"]).resolve()
    metadata_path = solution_metadata_path(path, run_id)
    if not path.exists() or not metadata_path.exists():
        raise ValueError(f"运行 {run_id} 的结果或元数据缺失：{path}")
    item = json.loads(metadata_path.read_text(encoding="utf-8"))
    if item.get("run_id") != run_id:
        raise ValueError(f"结果 {path} 的运行编号与索引不一致。")
    rows = read_table(path)
    position = int(entry["solution_row"]) - 1
    if position >= len(rows):
        raise ValueError(f"结果 {path} 的索引行号越界。")
    record = rows[position]
    if any(str(record[key]) != str(entry[key]) for key in ("instance_id", "method", "seed")):
        raise ValueError(f"结果 {path} 的数据行与运行索引不一致。")
    # 旧快照允许其精确的六位截断形式，避免正常重写 CSV 后被误判；其他改值仍拒绝。
    if any(key in record and str(record[key]) not in {str(value), str(format_csv_number(value))}
           for key, value in item.get("record", {}).items()):
        raise ValueError(f"结果 {path} 的原始数据行已改变，不能安全重评。")
    return path, position, metadata_path


def indexed_solution(directory: Path, run_id: str | None) -> Path | None:
    """保留按编号获取路径的调用接口，实际定位由索引中的行号完成。"""

    located = solution_record_location(directory, run_id)
    return located[0] if located else None


def generation_value(metadata: Mapping[str, Any]) -> str:
    """只使用真实记录的已完成迭代数；精确法和缺失历史信息记 NA。"""

    if metadata.get("method") == "exact":
        return "NA"
    for key in ("generations", "iterations", "gen"):
        value = metadata.get(key)
        if value not in {None, "", "NA", "None"}:
            number = int(value)
            if number < 0:
                raise ValueError("已完成迭代次数不能为负数。")
            return str(number)
    return "NA"


def grouped_result_headers(method: str, *, show_time: bool = True) -> list[str]:
    columns = GROUPED_EXACT_RESULT_COLUMNS if method == "exact" else GROUPED_RESULT_COLUMNS
    return ["CPU时间(秒)" if name == "CPU/s" else name for name in columns
            if show_time or name != "Experiment Time"]


def _protected_result_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"SP", "GD", "HV"}}


def _append_solution_record(path: Path, row: Mapping[str, Any], metadata: Mapping[str, Any],
                            run_id: str, log_path: Path, pareto_path: Path | None) -> int:
    """按实例和算法追加一行，同时登记该行的运行编号，防止相同种子实验混淆。"""

    try:
        from .indicators import _write_csv
    except ImportError:
        from indicators import _write_csv
    directory = path.parents[1]
    entries = read_solution_index(directory)
    if any(entry["run_id"] == run_id for entry in entries):
        raise ValueError(f"结果索引已包含运行 {run_id}。")
    meta_path = solution_metadata_path(path, run_id)
    if meta_path.exists():
        raise FileExistsError(f"运行元数据已存在：{meta_path}")
    records = read_table(path)
    if SHOW_EXPERIMENT_TIME:
        for entry in entries:
            if (directory / entry["solution_path"]).resolve() == path.resolve() and int(entry["solution_row"]) <= len(records):
                records[int(entry["solution_row"]) - 1].setdefault("Experiment Time", entry["Experiment Time"])
    gen = generation_value(metadata)
    records.append({**row, "gen": gen})
    headers = grouped_result_headers(metadata["method"], show_time=SHOW_EXPERIMENT_TIME)
    output = [{name: record.get(COLUMN_ALIASES.get(name, name), "NA") for name in headers} for record in records]
    _write_csv(path, headers, [{name: "NA" if value is None else value for name, value in record.items()}
                               for record in output])
    position = len(records)
    saved_row = read_table(path)[-1]
    item = {"schema_version": 2, "run_id": run_id, "metadata": {**metadata, "solution_row": position, "gen": gen},
            "record": _protected_result_fields(saved_row), "solution_path": str(path),
            "pareto_path": str(pareto_path) if pareto_path else None, "log_path": str(log_path)}
    _write_json(meta_path, item)
    entry = {"run_id": run_id, "Experiment Time": format_experiment_time(metadata.get("run_started_at")),
             "instance_id": metadata["instance_id"], "method": metadata["method"], "seed": metadata["seed"],
             "gen": gen, "solution_path": path.relative_to(directory).as_posix(), "solution_row": position,
             "pareto_path": pareto_path.relative_to(directory.parent / "pareto").as_posix() if pareto_path else "NA"}
    _write_csv(directory / "index.csv", SOLUTION_INDEX_COLUMNS, [*entries, entry])
    return position


def _write_solution_record(path: Path, row: Mapping[str, Any], metadata: Mapping[str, Any],
                           run_id: str, log_path: Path | None, pareto_path: Path | None = None,
                           headers: Sequence[str] | None = None) -> None:
    """独占写入一条实验记录，并登记独立元数据和索引；不产生算法汇总文件。"""

    try:
        from .indicators import _write_csv
    except ImportError:
        from indicators import _write_csv
    path = Path(path).resolve()
    directory = path.parents[2]
    entries = read_solution_index(directory)
    if any(entry["run_id"] == run_id for entry in entries):
        raise ValueError(f"结果索引已包含运行 {run_id}。")
    meta_path = solution_metadata_path(path)
    if path.exists() or meta_path.exists():
        raise FileExistsError(f"单次结果已存在，禁止覆盖：{path}")
    headers = list(headers) if headers is not None else list(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerow({key: "NA" if row.get(key) is None else format_csv_number(row[key]) for key in headers})
    item = {"schema_version": 1, "run_id": run_id, "metadata": dict(metadata),
            "solution_path": str(path), "pareto_path": str(pareto_path) if pareto_path else None,
            "log_path": str(log_path) if log_path else None}
    _write_json(meta_path, item)
    record = {"run_id": run_id, "Experiment Time": format_experiment_time(metadata.get("run_started_at")),
              "instance_id": metadata["instance_id"], "method": metadata["method"], "seed": metadata["seed"],
              "gen": metadata.get("generations", metadata.get("iterations", "NA")) if metadata["method"] != "exact" else "NA",
              "solution_path": path.relative_to(directory).as_posix(),
              "solution_row": 1,
              "pareto_path": pareto_path.relative_to(directory.parent / "pareto").as_posix() if pareto_path else "NA"}
    _write_csv(directory / "index.csv", SOLUTION_INDEX_COLUMNS, [*entries, record])


def _unlinked_solution_path(directory: Path, metadata: Mapping[str, Any], reserved: set[Path] | None = None) -> Path:
    """为精确法或无可靠前沿的历史记录命名，未知信息用 NA，不从当前默认值推断。"""

    method = canonical_method(metadata["method"])
    started = metadata.get("run_started_at")
    stamp = "NA" if format_experiment_time(started) == "NA" else datetime.fromisoformat(str(started)).strftime("%Y%m%d-%H%M%S")
    generation = metadata.get("generations", metadata.get("iterations", "NA"))
    generation = "NA" if generation in {None, "", "NA", "None"} else generation
    stem = f"seed{metadata['seed']}" + ("" if method == "exact" else f"_gen{generation}") + f"_{stamp}"
    folder = Path(directory).resolve() / f"ins_{int(metadata['instance_id']):02d}" / method
    path, count = folder / f"{stem}.csv", 1
    while path.exists() or solution_metadata_path(path).exists() or (reserved is not None and path in reserved):
        count += 1
        path = folder / f"{stem}_{count:02d}.csv"
    if reserved is not None:
        reserved.add(path)
    return path


def format_experiment_time(value: Any) -> str:
    """仅格式化 CSV 显示值，精确到分钟且不显示时区，不改变日志中的原始时间。"""

    if value is None or str(value).strip() in {"", "NA", "None"}:
        return "NA"
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return moment.strftime("%Y-%m-%d %H:%M")


def read_log_metadata(path: Path) -> dict[str, str]:
    """读取日志中最后出现的键值，不修改原文件。"""

    metadata = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator:
                metadata[key] = value
    return metadata


def pareto_metadata_path(path: Path) -> Path:
    """按前沿的相对路径保存元数据，兼容旧合并表和新单次实验目录。"""

    path = Path(path).resolve()
    directory = next(parent for parent in path.parents if parent.name == "pareto")
    return directory.parent / "pareto_metadata" / path.relative_to(directory).with_suffix(".json")


def pareto_run_path(directory: Path, metadata: Mapping[str, Any], reserved: set[Path] | None = None) -> Path:
    """记录实际种子、已完成迭代数和开始时间；同秒重名追加序号，不覆盖旧实验。"""

    seed = metadata["seed"]
    generation = metadata.get("generations", metadata.get("iterations"))
    generation = "NA" if generation in {None, "", "NA", "None"} else int(generation)
    if generation != "NA" and generation < 0:
        raise ValueError("已完成迭代次数不能为负数。")
    started = metadata.get("run_started_at")
    stamp = "NA" if format_experiment_time(started) == "NA" else datetime.fromisoformat(str(started)).strftime("%Y%m%d-%H%M%S")
    folder = Path(directory).resolve() / f"ins_{int(metadata['instance_id']):02d}" / canonical_method(metadata["method"])
    stem = f"seed{seed}_gen{generation}_{stamp}"
    path, count = folder / f"{stem}.csv", 1
    while path.exists() or pareto_metadata_path(path).exists() or (reserved is not None and path in reserved):
        count += 1
        path = folder / f"{stem}_{count:02d}.csv"
    if reserved is not None:
        reserved.add(path)
    return path


def _register_pareto_run(path: Path, item: Mapping[str, Any]) -> None:
    """索引每次实验的文件位置，不向目标结果表或前沿 CSV 增加诊断列。"""

    try:
        from .indicators import _write_csv
    except ImportError:
        from indicators import _write_csv
    directory = path.parents[2]
    target = directory / "index.csv"
    records = []
    if target.exists():
        with target.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != PARETO_INDEX_COLUMNS:
                raise ValueError(f"前沿索引表头不匹配：{target}")
            records = list(reader)
    metadata = item["metadata"]
    record = {"run_id": item["run_id"], "Experiment Time": format_experiment_time(metadata.get("run_started_at")),
              "instance_id": metadata["instance_id"], "method": canonical_method(metadata["method"]),
              "seed": metadata["seed"], "gen": metadata.get("generations", metadata.get("iterations", "NA")),
              "pareto_path": path.relative_to(directory).as_posix()}
    records = [row for row in records if row["run_id"] != item["run_id"]]
    _write_csv(target, PARETO_INDEX_COLUMNS, [*records, record])


def _write_json(path: Path, value: Any) -> None:
    """原子替换运行索引，避免中断留下半份 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.stem + "_", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_pareto_runs(path: Path) -> list[dict[str, Any]]:
    """读取单次实验及旧合并表；使用唯一编号而不是时间或种子区分运行。"""

    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(PARETO_COLUMNS[1:]).issubset(reader.fieldnames or []):
            raise ValueError(f"前沿 {path} 缺少运行标识或完整原始目标。")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"前沿 {path} 存在列数不完整的记录。")
    combined = re.fullmatch(r"ins_\d+", path.parent.name) is not None and path.parent.parent.name == "pareto"
    single = re.fullmatch(r"ins_\d+", path.parent.parent.name) is not None and path.parents[2].name == "pareto"
    if not combined and not single:
        log = path.parent.parent / "logs" / path.with_suffix(".log").name
        return [{"rows": rows, "metadata": read_log_metadata(log), "log": log,
                 "run_id": None, "metadata_path": None, "update_log": True,
                 "root": path.parent.parent, "row_start": 1, "row_count": len(rows)}]
    index_path = pareto_metadata_path(path)
    if not index_path.exists():
        raise ValueError(f"前沿 {path} 缺少运行行范围索引 {index_path}，不能安全区分多次实验。")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("schema_version") != 1:
        raise ValueError(f"前沿索引 {index_path} 的版本无效。")
    if single and len(index["runs"]) != 1:
        raise ValueError(f"单次前沿 {path} 必须恰好对应一次运行。")
    instance_folder, method = (path.parent, path.stem) if combined else (path.parent.parent, path.parent.name)
    result, cursor, identities = [], 0, set()
    for item in index["runs"]:
        start, count = item["row_start"], item["row_count"]
        if start != cursor + 1 or count < 0 or cursor + count > len(rows) or item["run_id"] in identities:
            raise ValueError(f"前沿 {path} 与运行索引行范围不一致。")
        metadata = dict(item["metadata"])
        log = Path(item["log_path"])
        current = read_log_metadata(log)
        # 同名日志可能已被新运行覆盖，旧运行使用索引内自身的元数据快照。
        update_log = current.get("pareto_run_id") == item["run_id"] or (
            not current.get("pareto_run_id") and metadata.get("run_started_at") not in {None, "", "NA", "None"}
            and current.get("run_started_at") == metadata["run_started_at"])
        if update_log:
            metadata.update(current)
        run_rows = rows[cursor:cursor + count]
        if int(metadata["instance_id"]) != int(instance_folder.name[4:]) or canonical_method(metadata["method"]) != method:
            raise ValueError(f"前沿 {path} 的目录与运行标识不一致。")
        if any(int(row["instance_id"]) != int(metadata["instance_id"])
               or canonical_method(row["method"]) != method or str(row["seed"]) != str(metadata["seed"])
               for row in run_rows):
            raise ValueError(f"前沿 {path} 混入了其他运行的记录。")
        result.append({"rows": run_rows, "metadata": metadata, "log": log,
                       "run_id": item["run_id"], "metadata_path": index_path, "update_log": update_log,
                       "root": instance_folder.parent.parent, "row_start": start, "row_count": count})
        cursor += count
        identities.add(item["run_id"])
    if cursor != len(rows):
        raise ValueError(f"前沿 {path} 存在未登记的运行数据，停止读取以避免错误重评。")
    return result


def append_pareto_run(path: Path, rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any],
                      log_path: Path, *, run_id: str | None = None) -> dict[str, Any]:
    """新目录独占保存一次前沿；保留旧合并表追加接口，以便读取和迁移。"""

    try:
        from .indicators import _write_csv
    except ImportError:
        from indicators import _write_csv
    path = Path(path).resolve()
    index_path = pareto_metadata_path(path)
    single = path.parents[2].name == "pareto"
    if single and (path.exists() or index_path.exists()):
        raise FileExistsError(f"单次实验文件已存在，禁止覆盖：{path}")
    existing = read_pareto_runs(path) if path.exists() else []
    old_rows = [row for run in existing for row in run["rows"]]
    if not path.exists() and index_path.exists():
        raise ValueError(f"前沿 CSV 缺失但索引仍存在：{path}")
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {"schema_version": 1, "runs": []}
    item = {"run_id": run_id or uuid4().hex, "row_start": len(old_rows) + 1, "row_count": len(rows),
            "log_path": str(Path(log_path).resolve()), "metadata": dict(metadata)}
    output = [{key: format_csv_number(row[key]) for key in PARETO_COLUMNS} for row in rows]
    if single:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=PARETO_COLUMNS)
            writer.writeheader()
            writer.writerows(output)
    else:
        _write_csv(path, PARETO_COLUMNS, [*old_rows, *output])
    index["runs"].append(item)
    _write_json(index_path, index)
    if single:
        _register_pareto_run(path, item)
    return item


def update_pareto_run_metadata(index_path: Path, run_id: str, values: Mapping[str, Any]) -> None:
    """只更新一次运行的重评元数据，不改变前沿、其他运行或行范围。"""

    index = json.loads(index_path.read_text(encoding="utf-8"))
    item = next(item for item in index["runs"] if item["run_id"] == run_id)
    item["metadata"].update(values)
    _write_json(index_path, index)


def _validate_table_header(headers: Sequence[str], path: Path) -> None:
    """有无时间列均可读取，并兼容原有中文时间表头。"""

    columns = [COLUMN_ALIASES.get(name, name) for name in headers]
    if columns not in (RESULT_COLUMNS, RESULT_COLUMNS[1:], EXACT_RESULT_COLUMNS, EXACT_RESULT_COLUMNS[1:],
                       GROUPED_RESULT_COLUMNS, GROUPED_RESULT_COLUMNS[1:],
                       GROUPED_EXACT_RESULT_COLUMNS, GROUPED_EXACT_RESULT_COLUMNS[1:]):
        raise ValueError(f"{path} 的表头不是当前汇总格式，请先备份并迁移旧结果。")


def read_table(path: Path) -> list[dict[str, str]]:
    """统一时间列别名；仍拒绝把旧版单实例表误当成汇总表追加。"""

    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        _validate_table_header(reader.fieldnames or [], path)
        rows = [{COLUMN_ALIASES.get(name, name): value for name, value in row.items()} for row in reader]
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{path} 存在列数不完整的记录。")
    return rows


def write_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """按开关输出时间列，保留其他列名并安全替换，避免截断已有实验记录。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    exact = path.stem == "exact" or any(row.get("method") == "exact" for row in rows)
    headers = EXACT_RESULT_COLUMNS if exact else RESULT_COLUMNS
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as file:
            headers = next(csv.reader(file), [])
        _validate_table_header(headers, path)
    # 旧版 exact 表自动补列，历史未知值由下方写为 NA，不回算或伪造。
    if exact and not any(COLUMN_ALIASES.get(name, name) == "Z1_PRIME" for name in headers):
        headers = list(headers)
        headers.insert(headers.index("Z1") + 1, "Z1_PRIME")
    time_header = next((name for name in headers if COLUMN_ALIASES.get(name, name) == RESULT_COLUMNS[0]), RESULT_COLUMNS[0])
    headers = [name for name in headers if COLUMN_ALIASES.get(name, name) != RESULT_COLUMNS[0]]
    if SHOW_EXPERIMENT_TIME:
        headers.insert(0, time_header)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
                                         prefix=path.stem + "_", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                normalized = {COLUMN_ALIASES.get(name, name): value for name, value in row.items()}
                if SHOW_EXPERIMENT_TIME:
                    normalized[RESULT_COLUMNS[0]] = format_experiment_time(normalized.get(RESULT_COLUMNS[0]))
                writer.writerow({name: "NA" if normalized.get(COLUMN_ALIASES.get(name, name)) is None
                                 else format_csv_number(normalized[COLUMN_ALIASES.get(name, name)]) for name in headers})
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_result(path: Path, row: Mapping[str, Any]) -> int:
    """追加实验并返回数据行号（不含表头），供日志精确定位，不向 CSV 添加列。"""

    rows = read_table(path)
    write_table(path, [*rows, row])
    return len(rows) + 1

def start_run() -> tuple[str, float]:
    """记录本地带时区的实验开始日期，以及当前进程的累计 CPU 秒数。"""

    return datetime.now().astimezone().isoformat(timespec="microseconds"), time.process_time()


def finish_run(result: dict[str, Any], clock: tuple[str, float]) -> dict[str, Any]:
    """CPU 耗时含当前进程所有线程，不含睡眠等待；不含最终指标和文件保存。"""

    result["run_started_at"] = clock[0]
    result["cpu_seconds"] = time.process_time() - clock[1]
    return result


def get_default_seed(definition: Any) -> int:
    """读取算法构造函数或求解函数的 seed 默认值，不导入其他算法。"""

    parameter = inspect.signature(definition).parameters.get("seed")
    if parameter is None or parameter.default is None or parameter.default is inspect.Parameter.empty:
        return DEFAULT_SEED
    return parameter.default


def resolve_seed(method: str, instance_id: int, seed: int | None, *, default_seed: int = DEFAULT_SEED) -> int:
    """显式种子优先，否则使用对应算法的默认值；实例编号不参与偏移。"""

    value = default_seed if seed is None else seed
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2_000_000_000:
        raise ValueError("随机种子必须是 [0,2000000000] 范围内的整数。")
    return value


def _objective_values(result: dict[str, Any], method: str) -> dict[str, Any]:
    """统一列名；精确法只把被证明最优的阶段值写入汇总表。"""

    if method == "exact":
        stages = result["stages"]
        def optimal(stage: str) -> Any:
            summary = stages.get(stage, {})
            return summary.get("objective_value") if summary.get("status") == "OPTIMAL" else None
        return {"Z1": optimal("z1_original"), "Z1_PRIME": optimal("z1_prime"), "Z2": optimal("z2")}
    else:
        objectives = result.get("objectives", {})
        return {"Z1": objectives.get("z1_original_value"), "Z2": objectives.get("z2_operating_cost")}


def save_run(result: dict[str, Any], data: Any, log_path: str | Path, solution_path: str | Path,
             metric_config_path: str | Path | None = None, data_seed: int | None = None,
             *, _individual_solution: bool = False) -> dict[str, Any]:
    """默认按实例/算法追加结果；私有旧格式入口只用于历史兼容性验证。"""

    # 指标重评也调用本模块的 CSV 工具，按需导入可避免相互加载。
    try:
        from .indicators import METRIC_CONFIG_DIR, data_signature, evaluate_front, load_or_create_config, spacing_scale
    except ImportError:
        from indicators import METRIC_CONFIG_DIR, data_signature, evaluate_front, load_or_create_config, spacing_scale

    log_path, solution_path = Path(log_path), Path(solution_path).with_suffix(".csv")
    method = "exact" if "stages" in result else result["optimization_method"]
    method = canonical_method(method)
    solution_directory = solution_path.parent.resolve()
    result_root = solution_directory.parent
    grouped_path = solution_directory / f"ins_{result['instance_id']:02d}" / f"{method}.csv"
    position = 1 if _individual_solution else len(read_table(grouped_path)) + 1
    result["method"], result["data_seed"] = method, data_seed
    identity = uuid4().hex
    metadata = read_log_metadata(log_path)
    metadata.update(instance_id=result["instance_id"], method=method, seed=str(result["seed"]),
                    run_started_at=result.get("run_started_at"), solution_row=position,
                    solution_run_id=identity, data_signature=data_signature(data))
    for key in ("generations", "iterations"):
        if result.get(key) is not None:
            metadata[key] = result[key]
    if metadata.get("generations", metadata.get("iterations")) is None and "history" in result:
        metadata["generations"] = len(result["history"])
    pareto_path = None
    if method == "exact":
        # 不同阶段的最优值不是同一个解，绝不能拼接成一个伪 Pareto 点。
        metrics = {"SP": None, "GD": None, "HV": None, "pareto_size": None,
                   "metric_config_id": None, "metric_status": "NOT_APPLICABLE_NO_PARETO_FRONT"}
        front, config = [], None
        result["objective_1"] = "z1_original"
        result["objective_approximation"] = "z1_prime"
        result["objective_2"] = "z2"
        solution_path = _unlinked_solution_path(solution_directory, metadata) if _individual_solution else grouped_path
        metadata["exact_stages"] = json.dumps(result["stages"], ensure_ascii=False)
    else:
        # 标准项目布局与命令行共用 data 下的基准；自定义输出目录仍在其根下查找。
        config_root = result_root.parent / "data" if result_root.name == "results" else result_root
        config_path = Path(metric_config_path) if metric_config_path is not None else (
            config_root / METRIC_CONFIG_DIR / f"ins_{result['instance_id']:02d}.json")
        config = load_or_create_config(config_path, result["instance_id"], data)
        metrics, front = evaluate_front(result["pareto_front"], config)
        result["metric_config_path"] = str(config_path.resolve())
        if not front:
            result["status"] = "NO_FEASIBLE_SOLUTION"
            result["objectives"]["z1_original_value"] = None
            result["objectives"]["z2_operating_cost"] = None
            result["selected_pareto_row"] = None
        else:
            # 折中点必须属于实际保存的前沿；禁止拼接两个不同解的单目标极值。
            objectives = result.get("objectives", {})
            selected = (objectives.get("z1_original_value"), objectives.get("z2_operating_cost"))
            if selected not in front:
                raise ValueError("选定折中解的 Z1/Z2 不属于最终可行 Pareto 前沿，已停止保存。")
            result["selected_pareto_row"] = front.index(selected) + 1
        started_at = format_experiment_time(result.get("run_started_at"))
        rows = [dict(zip(PARETO_COLUMNS, [started_at, result["instance_id"], method, result["seed"], z1, z2]))
                for z1, z2 in front]
        metadata.update({"instance_id": result["instance_id"], "method": method, "seed": str(result["seed"]),
                    "run_started_at": result.get("run_started_at"), "data_signature": data_signature(data),
                    "solution_row": position,
                    "status": result["status"], "selected_pareto_row": result["selected_pareto_row"],
                    "final_metric_config": json.dumps(config, ensure_ascii=False)})
        reserved = set()
        while True:
            pareto_path = pareto_run_path(result_root / "pareto", metadata, reserved)
            solution_path = solution_directory / pareto_path.relative_to(result_root / "pareto") if _individual_solution else grouped_path
            if not _individual_solution or (not solution_path.exists() and not solution_metadata_path(solution_path).exists()):
                break
        metadata["solution_path"] = str(solution_path)
        saved = append_pareto_run(pareto_path, rows, metadata, log_path, run_id=identity)
        result["pareto_run_id"] = saved["run_id"]
        result["pareto_row_start"], result["pareto_row_count"] = saved["row_start"], saved["row_count"]
        if result["selected_pareto_row"] is not None:
            result["selected_pareto_row"] += saved["row_start"] - 1
        result["pareto_path"] = str(pareto_path.resolve())
    result["solution_path"], result["run_id"] = str(solution_path.resolve()), identity
    result["metrics"] = metrics
    extra = {"instance_id": result["instance_id"], "method": method,
             "seed": result["seed"], "data_seed": data_seed,
             "run_started_at": result.get("run_started_at"), "cpu_seconds": result.get("cpu_seconds"),
             "runtime_seconds": result.get("runtime_seconds"), **metrics, "status": result["status"]}
    extra.update(solution_path=result["solution_path"], solution_run_id=identity, run_id=identity)
    if method != "exact":
        # 数据签名只保存在日志中，指标重评仍可核对问题数据，无需在每个前沿点重复显示。
        extra.update(pareto_path=result["pareto_path"], selected_pareto_row=result["selected_pareto_row"],
                     data_signature=data_signature(data), pareto_run_id=result["pareto_run_id"],
                     pareto_row_start=result["pareto_row_start"], pareto_row_count=result["pareto_row_count"])
    # 同一实例和算法的不同种子、重复实验逐行追加，代数不从当前默认参数推断。
    row = {RESULT_COLUMNS[0]: result.get("run_started_at"), "instance_id": result["instance_id"],
           "method": method, "seed": result["seed"], **_objective_values(result, method),
           **{key: metrics[key] for key in ("SP", "GD", "HV")}, RESULT_COLUMNS[-1]: result.get("cpu_seconds")}
    row[RESULT_COLUMNS[0]] = format_experiment_time(row[RESULT_COLUMNS[0]])
    if not SHOW_EXPERIMENT_TIME:
        row.pop(RESULT_COLUMNS[0])
    metadata.update(extra)
    if _individual_solution:
        _write_solution_record(solution_path, row, metadata, identity, log_path, pareto_path)
        result["solution_row"] = 1
    else:
        result["solution_row"] = _append_solution_record(solution_path, row, metadata, identity, log_path, pareto_path)
        extra["gen"] = generation_value(metadata)
    extra["solution_row"] = result["solution_row"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w" if method == "exact" else "a", encoding="utf-8") as file:
        file.write("\n" + "\n".join(f"{key}={value}" for key, value in extra.items()) + "\n")
        if method == "exact":
            file.write("objective_1=z1_original\nobjective_approximation=z1_prime\nobjective_2=z2\n")
            file.write("exact_stages=" + json.dumps(result["stages"], ensure_ascii=False) + "\n")
        if config is not None:
            if front:
                file.write(f"sp_scale={spacing_scale(front, config)}\n")
                file.write("sp_scale_source=" + ("current_front_mean" if config.get("scale") is None else "fixed_config") + "\n")
            file.write("final_metric_config=" + json.dumps(config, ensure_ascii=False, allow_nan=False) + "\n")
    return result


# 旧版单实例 CSV 的备份与迁移。
def migrate_solutions(directory: str | Path) -> dict:
    """保留目标值与指标原字符串；不伪造历史日期、随机种子或真实 CPU 耗时。"""

    directory = Path(directory).resolve()
    sources, grouped = [], {}
    for path in sorted(directory.glob("ins_*.csv")):
        raw = path.read_bytes()
        with path.open(encoding="utf-8-sig", newline="") as file:
            records = list(csv.DictReader(file))
        if len(records) != 1:
            raise ValueError(f"旧结果 {path} 应恰好有一条记录。")
        record = records[0]
        match = re.fullmatch(r"ins_(\d+)(?:_(cpt_qlmopso|cpt-qlmopso|mopso|qlmopso|moead|nsga2|rlhha|improve_rlhha|improve-rlhha))?(?:_seed(\d+))?", path.stem)
        if match is None:
            raise ValueError(f"不能识别旧结果文件名：{path.name}")
        instance_id = record.get("instance_id") or match[1]
        method = canonical_method(record.get("method") or match[2] or "exact")
        log = directory.parent / "logs" / path.with_suffix(".log").name
        metadata = {}
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if separator:
                    metadata[key] = value
        def objective(prefix):
            return next((value or "NA" for key, value in record.items()
                         if key == prefix or key.startswith(prefix + "(") or key == prefix + "最优值"), "NA")
        row = {RESULT_COLUMNS[0]: metadata.get("run_started_at", "NA"), "instance_id": str(int(instance_id)),
               "method": method, "seed": record.get("seed") or match[3] or metadata.get("seed", "NA"),
               "Z1": objective("Z1"), "Z2": objective("Z2"),
               **{key: record.get(key) or "NA" for key in ("SP", "GD", "HV")},
               RESULT_COLUMNS[-1]: metadata.get("cpu_seconds", "NA")}
        if method == "exact":
            row["Z1_PRIME"] = "NA"
            for name in ("Z1_PRIME", "Z1_prime", "Z1'"):
                value = objective(name)
                if value != "NA":
                    row["Z1_PRIME"] = value
                    break
        target = algorithm_csv(path, method)
        if target not in grouped:
            grouped[target] = read_table(target)
        grouped[target].append(row)
        sources.append({"source": path, "sha256": hashlib.sha256(raw).hexdigest(),
                        "target": target.name, "row": len(grouped[target]), "record": row})
    if not sources:
        return {"migrated": 0, "backup": None, "files": []}
    backup = directory.parent / "legacy_solutions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True, exist_ok=False)
    # 先验证并备份全部原件；如正在运行的旧进程改变源文件，则终止而不移除原件。
    for item in sources:
        path = item["source"]
        shutil.copy2(path, backup / path.name)
        if hashlib.sha256((backup / path.name).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"迁移过程中源结果发生变化：{path}")
    manifest = {"note": "旧表的 CPU 时间列实际是经过时长，不能还原真实进程 CPU 时间；未知日期、CPU 时间与种子记 NA。",
                "sources": [{**item, "source": str(item["source"])} for item in sources]}
    (backup / "migration.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for path, rows in grouped.items():
        write_table(path, rows)
    for item in sources:
        path = item["source"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"源结果在汇总后发生变化，已保留原件，请人工核查：{path}")
    for item in sources:
        item["source"].unlink()
    return {"migrated": len(sources), "backup": str(backup), "files": sorted(path.name for path in grouped)}


def consolidate_solutions(directory: str | Path) -> dict[str, Any]:
    """备份后将独立结果合并为 实例/算法.csv；保留编号、原始值及每次实验的元数据。"""

    try:
        from .indicators import _write_csv
    except ImportError:
        from indicators import _write_csv
    directory = Path(directory).resolve()
    entries = read_solution_index(directory)
    if not entries:
        return {"migrated": 0, "backup": None, "files": []}
    if all(is_grouped_solution(directory / entry["solution_path"]) for entry in entries):
        for entry in entries:
            solution_record_location(directory, entry["run_id"])
        return {"migrated": 0, "backup": None, "files": sorted({entry["solution_path"] for entry in entries})}
    groups, prepared = {}, []
    sources = {directory / "index.csv"}
    for entry in entries:
        located = solution_record_location(directory, entry["run_id"])
        if located is None:
            raise ValueError("已有结果缺少运行编号，不能安全合并。")
        old, position, old_metadata = located
        row = read_table(old)[position]
        item = json.loads(old_metadata.read_text(encoding="utf-8"))
        meta = item["metadata"]
        gen = generation_value({**meta, "gen": entry["gen"]})
        target = directory / f"ins_{int(row['instance_id']):02d}" / f"{canonical_method(row['method'])}.csv"
        records = groups.setdefault(target, [])
        record = {key: format_csv_number(row.get(key, "NA")) for key in (
            GROUPED_EXACT_RESULT_COLUMNS if row["method"] == "exact" else GROUPED_RESULT_COLUMNS)}
        record["gen"] = gen
        records.append(record)
        new_position = len(records)
        new_entry = {**entry, "gen": gen, "solution_path": target.relative_to(directory).as_posix(),
                     "solution_row": str(new_position)}
        new_meta_path = solution_metadata_path(target, entry["run_id"])
        item.update(schema_version=2, solution_path=str(target), record=_protected_result_fields(record))
        item["metadata"].update(solution_path=str(target), solution_row=new_position, gen=gen,
                                previous_solution_file=str(old))
        front = Path(item["pareto_path"]) if item.get("pareto_path") else None
        front_run = read_pareto_runs(front)[0] if front is not None and front.exists() else None
        if front_run is not None and front_run["run_id"] != entry["run_id"]:
            raise ValueError(f"结果 {old} 与前沿的运行编号不一致。")
        log = Path(item["log_path"]) if item.get("log_path") else None
        prepared.append({"old": old, "old_metadata": old_metadata, "target": target, "item": item,
                         "metadata_path": new_meta_path, "entry": new_entry, "front_run": front_run, "log": log})
        sources.update({old, old_metadata})
        if front_run is not None:
            sources.add(front_run["metadata_path"])
        if log is not None and log.exists():
            sources.add(log)
    for target in groups:
        if target.exists() and target not in sources:
            raise FileExistsError(f"目标表已存在但未登记在索引中，禁止覆盖：{target}")
    backup = directory.parent / "legacy_solutions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    for path in sources:
        target = backup / "backup" / path.relative_to(directory.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != hashes[path]:
            raise ValueError(f"备份校验失败：{path}")
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
        raise ValueError("备份期间实验文件发生变化，已停止合并。")
    for target, records in groups.items():
        headers = grouped_result_headers(records[0]["method"])
        _write_csv(target, headers, [{name: row[COLUMN_ALIASES.get(name, name)] for name in headers}
                                     for row in records])
    for item in prepared:
        _write_json(item["metadata_path"], item["item"])
    _write_csv(directory / "index.csv", SOLUTION_INDEX_COLUMNS, [item["entry"] for item in prepared])
    for item in prepared:
        located = solution_record_location(directory, item["entry"]["run_id"])
        if located is None or located[0] != item["target"] or located[1] + 1 != int(item["entry"]["solution_row"]):
            raise ValueError("新算法表的数据行与运行编号不一致，旧文件仍保留。")
        updates = {"solution_path": str(item["target"]), "solution_row": item["entry"]["solution_row"]}
        run = item["front_run"]
        if run is not None:
            update_pareto_run_metadata(run["metadata_path"], run["run_id"], updates)
        log = item["log"]
        if log is not None and log.exists():
            current = read_log_metadata(log)
            if item["entry"]["run_id"] in {current.get("solution_run_id"), current.get("pareto_run_id")}:
                with log.open("a", encoding="utf-8") as file:
                    file.write("\n" + "\n".join(f"{key}={value}" for key, value in updates.items()) + "\n")
    report = {"migrated": len(prepared), "algorithm_tables": len(groups), "backup": str(backup / "backup"),
              "files": sorted(str(path) for path in groups),
              "runs": [{"run_id": item["entry"]["run_id"], "source": str(item["old"]),
                        "target": str(item["target"]), "solution_row": item["entry"]["solution_row"],
                        "gen": item["entry"]["gen"]} for item in prepared]}
    _write_json(backup / "migration.json", report)
    removed = ({item["old"] for item in prepared} - set(groups)) | (
        {item["old_metadata"] for item in prepared} - {item["metadata_path"] for item in prepared})
    for path in removed:
        allowed = directory if path.suffix == ".csv" else directory.parent / "solution_metadata"
        if not path.resolve().is_relative_to(allowed.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path]:
            raise ValueError("旧文件发生变化或路径超出范围，已保留原件。")
    for path in removed:
        path.unlink()
    for parent in {item["old"].parent for item in prepared if item["old"] not in groups}:
        if parent.is_relative_to(directory) and parent != directory and not any(parent.iterdir()):
            parent.rmdir()
    return report


def reorganize_solutions(directory: str | Path) -> dict[str, Any]:
    """拆分现有算法结果表；可靠匹配的运行与前沿同名，未知历史信息原样保留。"""

    directory = Path(directory).resolve()
    root = directory.parent
    tables = sorted(path for path in directory.glob("*.csv") if path.stem in METHODS)
    if not tables:
        return {"migrated": 0, "backup": None, "files": []}
    fronts = [(path, read_pareto_runs(path)[0]) for path in sorted((root / "pareto").glob("ins_*/*/*.csv"))]
    prepared, reserved, used = [], set(), set()
    for table in tables:
        with table.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers, records = reader.fieldnames, list(reader)
        _validate_table_header(headers or [], table)
        for position, raw in enumerate(records, 1):
            row = {COLUMN_ALIASES.get(key, key): value for key, value in raw.items()}
            method = canonical_method(row["method"])
            candidates = []
            for path, run in fronts:
                meta = run["metadata"]
                if run["run_id"] in used or (str(meta["instance_id"]), meta["method"], str(meta["seed"])) != (
                    row["instance_id"], method, row["seed"]):
                    continue
                shown, started = row.get("Experiment Time"), meta.get("run_started_at")
                if shown not in {None, "", "NA"} and (started in {None, "", "NA", "None"}
                        or format_experiment_time(shown) != format_experiment_time(started)):
                    continue
                if run["rows"] and (float(row["Z1"]), float(row["Z2"])) not in {
                    (float(point["Z1"]), float(point["Z2"])) for point in run["rows"]}:
                    continue
                candidates.append((path, run))
            located = [item for item in candidates if str(item[1]["metadata"].get("solution_row")) == str(position)]
            if len(located) == 1:
                candidates = located
            matched = candidates[0] if len(candidates) == 1 else None
            log, front_path, front_run = None, None, None
            metadata = {}
            if matched is not None:
                front_path, front_run = matched
                metadata = dict(front_run["metadata"])
                identity, log = front_run["run_id"], front_run["log"]
                used.add(identity)
                target = directory / front_path.relative_to(root / "pareto")
                if target.exists() or solution_metadata_path(target).exists() or target in reserved:
                    raise FileExistsError(f"对应前沿的单次结果已存在：{target}")
                reserved.add(target)
            else:
                identity = uuid4().hex
                if method == "exact":
                    exact_logs = []
                    for path in (root / "logs").glob(f"ins_{int(row['instance_id']):02d}*seed{row['seed']}.log"):
                        current = read_log_metadata(path)
                        started = current.get("run_started_at")
                        if current.get("exact_stages") and started not in {None, "", "NA", "None"} and (
                            row.get("Experiment Time") not in {None, "", "NA"}
                            and format_experiment_time(started) == format_experiment_time(row["Experiment Time"])):
                            exact_logs.append((path, current))
                    if len(exact_logs) == 1:
                        log, metadata = exact_logs[0]
                metadata.update(instance_id=int(row["instance_id"]), method=method, seed=row["seed"])
                if metadata.get("run_started_at") in {None, "", "NA", "None"}:
                    metadata["run_started_at"] = row.get("Experiment Time")
                target = _unlinked_solution_path(directory, metadata, reserved)
            metadata.update(instance_id=int(row["instance_id"]), method=method, seed=row["seed"],
                            solution_path=str(target), solution_row=1, solution_run_id=identity,
                            source_table=str(table), source_row=position,
                            migration_match="PARETO" if matched else ("EXACT_LOG" if log else "UNMATCHED_HISTORY"))
            prepared.append({"source": table, "target": target, "row": raw, "headers": headers,
                             "metadata": metadata, "run_id": identity, "log": log,
                             "front": front_path, "front_run": front_run})
    backup = root / "legacy_solutions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    sources = set(tables) | {item["log"] for item in prepared if item["log"] is not None and item["log"].exists()}
    sources |= {item["front_run"]["metadata_path"] for item in prepared if item["front_run"] is not None}
    if (directory / "index.csv").exists():
        sources.add(directory / "index.csv")
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    for path in sources:
        target = backup / "backup" / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != hashes[path]:
            raise ValueError(f"结果备份校验失败：{path}")
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
        raise ValueError("备份期间实验文件发生变化，已停止拆分。")
    mapping = []
    for item in prepared:
        _write_solution_record(item["target"], item["row"], item["metadata"], item["run_id"],
                               item["log"], item["front"], item["headers"])
        updates = {"solution_path": str(item["target"]), "solution_row": 1, "solution_run_id": item["run_id"]}
        front_run = item["front_run"]
        if front_run is not None:
            update_pareto_run_metadata(front_run["metadata_path"], front_run["run_id"], updates)
        if item["log"] is not None and (front_run is None or front_run["update_log"]):
            with item["log"].open("a", encoding="utf-8") as file:
                file.write("\n" + "\n".join(f"{key}={value}" for key, value in updates.items()) + "\n")
        with item["target"].open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != item["headers"] or list(reader) != [format_csv_row(item["row"])]:
                raise ValueError(f"单次结果校验失败，旧表仍保留：{item['target']}")
        if indexed_solution(directory, item["run_id"]) != item["target"]:
            raise ValueError("单次结果索引校验失败。")
        mapping.append({"source": str(item["source"]), "source_row": item["metadata"]["source_row"],
                        "target": str(item["target"]), "run_id": item["run_id"],
                        "match": item["metadata"]["migration_match"]})
    report = {"migrated": len(prepared), "matched_pareto": len(used),
              "unmatched_history": sum(item["metadata"]["migration_match"] == "UNMATCHED_HISTORY" for item in prepared),
              "backup": str(backup / "backup"), "index": str(directory / "index.csv"), "runs": mapping}
    _write_json(backup / "migration.json", report)
    for table in tables:
        if table.parent != directory or hashlib.sha256(table.read_bytes()).hexdigest() != hashes[table]:
            raise ValueError("旧结果表发生变化，已保留原件。")
    for table in tables:
        table.unlink()
    return report


def migrate_pareto(directory: str | Path) -> dict[str, Any]:
    """将平铺文件和旧合并表拆成独立实验；先备份，再验证运行编号和原始目标后移除旧表。"""

    try:
        from .indicators import _read_front_rows
    except ImportError:
        from indicators import _read_front_rows
    directory = Path(directory).resolve()
    paths = sorted(set(directory.glob("ins_*.csv")) | set(directory.glob("ins_*/*.csv")))
    prepared, reserved = [], set()
    for path in paths:
        for run in read_pareto_runs(path):
            rows, metadata = run["rows"], dict(run["metadata"])
            signature = metadata.get("data_signature")
            if signature is None and metadata.get("final_metric_config"):
                signature = json.loads(metadata["final_metric_config"]).get("data_signature")
            if signature is None and rows:
                signature = rows[0].get("data_signature")
            if signature is None:
                raise ValueError(f"旧前沿 {path} 没有数据签名，无法安全迁移。")
            instance = int(rows[0]["instance_id"] if rows else metadata["instance_id"])
            method = canonical_method(rows[0]["method"] if rows else metadata["method"])
            seed = str(rows[0]["seed"] if rows else metadata["seed"])
            _read_front_rows(path, instance, signature)
            started = metadata.get("run_started_at")
            if started in {None, "", "NA", "None"} and rows:
                started = rows[0].get("Experiment Time")
            shown = format_experiment_time(started)
            output = [{"Experiment Time": row.get("Experiment Time", shown),
                       "instance_id": row["instance_id"], "method": method, "seed": row["seed"],
                       "Z1": row["Z1"], "Z2": row["Z2"]} for row in rows]
            selected = metadata.get("selected_pareto_row")
            selected = int(selected) - run["row_start"] + 1 if str(selected).isdigit() else None
            if selected is not None and not 1 <= selected <= len(rows):
                raise ValueError(f"前沿 {path} 的折中点行号不属于该次实验。")
            metadata.update(instance_id=instance, method=method, seed=seed, data_signature=signature,
                            run_started_at=started, previous_pareto_path=str(path))
            target = pareto_run_path(directory, metadata, reserved)
            identity = run["run_id"] or uuid4().hex
            metadata.update(pareto_path=str(target), pareto_run_id=identity, pareto_row_start=1,
                            pareto_row_count=len(rows), selected_pareto_row=selected)
            prepared.append({"source": path, "target": target, "rows": output, "metadata": metadata,
                             "run_id": identity, "log": run["log"], "update_log": run["update_log"],
                             "old_index": run["metadata_path"]})
    if not prepared:
        return {"migrated": 0, "backup": None, "files": []}
    if len({item["run_id"] for item in prepared}) != len(prepared):
        raise ValueError("旧前沿包含重复运行编号，已停止迁移。")
    backup = directory.parent / "legacy_pareto" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    old_indexes = {item["old_index"] for item in prepared if item["old_index"] is not None}
    sources = set(paths) | old_indexes | {item["log"] for item in prepared if item["log"].exists()}
    if (directory / "index.csv").exists():
        sources.add(directory / "index.csv")
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    for path in sources:
        target = backup / "backup" / path.relative_to(directory.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != hashes[path]:
            raise ValueError(f"备份校验失败：{path}")
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
        raise ValueError("备份期间实验文件发生变化，已停止迁移。")
    mapping = []
    for item in sorted(prepared, key=lambda value: (str(value["metadata"].get("run_started_at")), value["source"].name)):
        saved = append_pareto_run(item["target"], item["rows"], item["metadata"], item["log"], run_id=item["run_id"])
        updates = {"pareto_path": str(item["target"]), "pareto_run_id": saved["run_id"],
                   "pareto_row_start": 1, "pareto_row_count": saved["row_count"],
                   "selected_pareto_row": item["metadata"]["selected_pareto_row"]}
        # 只有日志仍属于这次实验时才更新它；重复种子的旧运行使用自身元数据快照。
        if item["update_log"]:
            item["log"].parent.mkdir(parents=True, exist_ok=True)
            with item["log"].open("a", encoding="utf-8") as file:
                file.write("\n" + "\n".join(f"{key}={value}" for key, value in updates.items()) + "\n")
        restored = read_pareto_runs(item["target"])[0]
        if restored["rows"] != [format_csv_row(row) for row in item["rows"]] or restored["run_id"] != item["run_id"]:
            raise ValueError(f"迁移校验失败，旧文件仍保留：{item['source']}")
        mapping.append({"source": str(item["source"]), "target": str(item["target"]),
                        "original_sha256": hashes[item["source"]], "run_id": saved["run_id"],
                        "row_start": saved["row_start"], "row_count": saved["row_count"]})
    report = {"migrated": len(prepared), "backup": str(backup / "backup"), "runs": mapping,
              "files": sorted(str(item["target"]) for item in prepared),
              "index": str(directory / "index.csv")}
    _write_json(backup / "migration.json", report)
    # 仅删除已备份并验证未变化的旧 CSV/索引，不递归移动或删除任何结果目录。
    for path in set(paths) | old_indexes:
        allowed = directory if path in paths else directory.parent / "pareto_metadata"
        if not path.resolve().is_relative_to(allowed.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path]:
            raise ValueError("旧前沿在迁移后发生变化，已保留原文件，请核查备份。")
    for path in set(paths) | old_indexes:
        path.unlink()
    return report


def round_saved_results(directory: str | Path) -> dict[str, Any]:
    """原地截断现有 CSV 并同步行快照，不创建备份目录；保留旧函数名供已有调用使用。"""

    try:
        from .indicators import _write_csv
    except ImportError:
        from indicators import _write_csv
    root = Path(directory).resolve()
    paths = sorted({path for folder in ("pareto", "solutions") for path in (root / folder).rglob("*.csv")})
    entries = read_solution_index(root / "solutions")
    locations, missing = [], []
    for entry in entries:
        path = root / "solutions" / entry["solution_path"]
        metadata_path = solution_metadata_path(path, entry["run_id"])
        if not path.exists() or not metadata_path.exists():
            # 仅整理现存数据，不恢复用户已经删除的历史文件或伪造行快照。
            missing.append({"run_id": entry["run_id"], "missing_csv": not path.exists(),
                            "missing_metadata": not metadata_path.exists()})
            continue
        locations.append(solution_record_location(root / "solutions", entry["run_id"]))
    prepared, cells = {}, 0
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers, rows = reader.fieldnames, list(reader)
        if not headers or any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"CSV 表头或数据列不完整，停止整理：{path}")
        output = [format_csv_row(row) for row in rows]
        cells += sum(row[key] != original[key] for row, original in zip(output, rows) for key in row)
        if output != rows:
            prepared[path] = (headers, output)
    snapshots = {}
    for path, position, metadata_path in locations:
        item = json.loads(metadata_path.read_text(encoding="utf-8"))
        if "record" not in item:
            continue
        # 修改输出格式不是用户篡改原始行；必须同步保护快照，重评才能继续定位。
        record = {key: format_csv_number(value) for key, value in item["record"].items()}
        if record != item["record"]:
            item["record"] = record
            snapshots[metadata_path] = item
    report = {"csv_files": len(paths), "updated_csv": len(prepared), "truncated_cells": cells,
              "updated_metadata": len(snapshots), "decimal_places": CSV_DECIMAL_PLACES, "backup": None,
              "missing_indexed_files": missing}
    if not prepared and not snapshots:
        return report
    sources = set(prepared) | set(snapshots)
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    for path in sorted(sources):
        if not path.is_relative_to(root):
            raise ValueError(f"文件不在结果目录内，停止整理：{path}")
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
        raise ValueError("整理前实验结果发生变化，停止整理。")
    for path, (headers, rows) in prepared.items():
        _write_csv(path, headers, rows)
    for path, item in snapshots.items():
        _write_json(path, item)
    for path, (headers, rows) in prepared.items():
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != headers or list(reader) != rows:
                raise ValueError(f"整理后的数据校验失败：{path}")
    missing_ids = {item["run_id"] for item in missing}
    for entry in entries:
        if entry["run_id"] not in missing_ids:
            solution_record_location(root / "solutions", entry["run_id"])
    report.update(files=[str(path.relative_to(root)) for path in sorted(sources)])
    return report


def main() -> int:
    """直接运行本文件时执行历史结果整理；正常导入不会触发迁移。"""

    parser = argparse.ArgumentParser(description="实验结果格式整理与旧结构迁移")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--truncate-results", "--round-results", dest="round_results", action="store_true",
                        help="原地将 results/pareto 和 solutions 的小数截断为最多六位，不创建备份目录")
    parser.add_argument("--migrate-pareto", action="store_true", help="备份并拆分旧前沿为 pareto/实例/算法/seedN_genN_日期-时分秒.csv")
    parser.add_argument("--group-solutions", "--migrate-solutions", dest="migrate_solutions", action="store_true",
                        help="备份并合并结果为 solutions/实例/算法.csv，新增 gen，不生成 summary")
    args = parser.parse_args()
    if sum((args.migrate_pareto, args.migrate_solutions, args.round_results)) > 1:
        parser.error("--migrate-pareto、--migrate-solutions 与 --truncate-results 不能同时使用。")
    if args.round_results:
        result = round_saved_results(args.directory or Path(__file__).resolve().parents[1] / "results")
        print(json.dumps(result, ensure_ascii=False))
        return 0
    directory = args.directory or Path(__file__).resolve().parents[1] / "results" / ("pareto" if args.migrate_pareto else "solutions")
    if args.migrate_solutions:
        if any(path.stem in METHODS for path in directory.glob("*.csv")):
            reorganize_solutions(directory)
        result = consolidate_solutions(directory)
    else:
        result = (migrate_pareto if args.migrate_pareto else migrate_solutions)(directory)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
