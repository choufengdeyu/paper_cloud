"""只为旧表兼容性测试构造历史汇总格式；真实实验始终使用独立结果文件。"""

from pathlib import Path

from src.indicators import _write_csv
from src.result_io import (
    SOLUTION_INDEX_COLUMNS, algorithm_csv, append_result, read_solution_index,
    read_table, save_run, solution_metadata_path, update_pareto_run_metadata,
    pareto_metadata_path,
)


def save_individual_run(*args, **kwargs):
    """构造上一版独立结果文件，继续验证旧输入的读取及迁移。"""

    return save_run(*args, **kwargs, _individual_solution=True)


def save_legacy_run(result, data, log_path, solution_path, *args, **kwargs):
    result = save_individual_run(result, data, log_path, solution_path, *args, **kwargs)
    current = Path(result["solution_path"])
    target = algorithm_csv(solution_path, result["method"]).resolve()
    position = append_result(target, read_table(current)[0])
    directory = current.parents[2]
    entries = [entry for entry in read_solution_index(directory) if entry["run_id"] != result["run_id"]]
    if entries:
        _write_csv(directory / "index.csv", SOLUTION_INDEX_COLUMNS, entries)
    else:
        (directory / "index.csv").unlink()
    current.unlink()
    solution_metadata_path(current).unlink()
    for parent in (current.parent, current.parent.parent):
        if not any(parent.iterdir()):
            parent.rmdir()
    result["solution_path"], result["solution_row"] = str(target), position
    if result.get("pareto_path"):
        update_pareto_run_metadata(pareto_metadata_path(Path(result["pareto_path"])), result["pareto_run_id"],
                                   {"solution_path": str(target), "solution_row": position})
    with Path(log_path).open("a", encoding="utf-8") as file:
        file.write(f"\nsolution_path={target}\nsolution_row={position}\n")
    return result
