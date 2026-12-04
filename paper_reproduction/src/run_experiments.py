"""实验命令行入口：（切换到当前目录）

cd paper_reproduction

使用示例：
    #单个算例实验
    python src/run_experiments.py --method exact --instance 1 --seed 1(seed参数可选)
    python src/run_experiments.py --method cpt-qlmopso --instance 1
    python src/run_experiments.py --method nsga2 --instance 1
    python src/run_experiments.py --method mopso --instance 1
    python src/run_experiments.py --method qlmopso --instance 1
    python src/run_experiments.py --method moead --instance 1
    python src/run_experiments.py --method rlhha --instance 1


    #同一算例，连续随机种子重复实验,包含两端，共 (end-start+1) 次）
    python src/run_experiments.py --method moead --instance 1 --seed-start 1 --seed-end 20

    #连续算例实验：
    python src/run_experiments.py --method exact --start 1 --end 30
    python src/run_experiments.py --method moead --start 1 --end 30
    python src/run_experiments.py --method mopso --start 1 --end 30
    python src/run_experiments.py --method nsga2 --start 1 --end 30
    python src/run_experiments.py --method rlhha --start 1 --end 30 


    #连续算例，连续随机种子：
    python src/run_experiments.py --method qlmopso --start 5 --end 10 --seed-start 3 --seed-end 20
    
    
exact 分别单独求解原始 Z1、近似 Z1' 和 Z2，不固定其他目标值；其他算法求解原始非线性 Z1 与 Z2；
求解过程中不使用 1-Z1 归一化；

可选参数:
`--time-limit` 和 `--mip-gap` 用来覆盖精确法默认设置：每阶段 3600 秒、相对最优间隙 0.01；

`--seed` 显式指定搜索种子；省略时读取对应算法定义中的 seed 默认值；
`--start` 和 `--end` 指定实例闭区间，也可用 `--instance` 指定单个实例；
`--seed-start` 和 `--seed-end` 指定每个实例的种子闭区间，可与实例区间组合；
总实验次数为实例数量乘以（种子终点减起点加 1），先遍历实例，再遍历种子；
`--metric-config-dir` 指定所有方法共用的固定评价配置；

最终 SP/GD/HV 由公共模块额外计算，不使用 RLHHA 的内部 HV/SP 学习反馈数值；
`--quiet` 关闭终端日志输出，但完整日志仍会写入 `results/logs/`。
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

try:
    from .exact_solver import solve_instance as solve_exact
    from .model import data_loader
    from .indicators import METRIC_CONFIG_DIR, load_or_create_config
    from .result_io import get_default_seed, resolve_seed
except ImportError:
    from exact_solver import solve_instance as solve_exact
    from model import data_loader
    from indicators import METRIC_CONFIG_DIR, load_or_create_config
    from result_io import get_default_seed, resolve_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = PROJECT_ROOT / "data" / "instances.csv"


def load_catalog() -> Dict[int, Dict[str, str]]:
    """读取实例索引，并以实例编号作为键返回。"""

    with CATALOG_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        rows = {int(row["instance_id"]): row for row in csv.DictReader(file)}
    if len(rows) != 30:
        raise ValueError(f"instances.csv 应包含 30 个实例，实际读取到 {len(rows)} 个。")
    return rows


def parse_args() -> argparse.Namespace:
    """解析单实例或实例闭区间，以及可组合使用的种子闭区间。"""

    parser = argparse.ArgumentParser(description="运行 SRICT 多设备协同调度实验")
    parser.add_argument(
        "--method",
        choices=("exact", "cpt-qlmopso", "mopso", "qlmopso", "moead", "nsga2", "naga2", "rlhha", "improve-rlhha", "improve_rlhha"),
        default="exact",
        help="求解方法：exact、cpt-qlmopso、mopso、qlmopso、moead、nsga2、rlhha；"
             "improve_rlhha 和 improve-rlhha 均为 rlhha 的历史兼容别名，naga2 为 nsga2 的兼容别名",
    )
    parser.add_argument("--instance", type=int, help="仅运行指定编号的实例")
    parser.add_argument("--start", type=int, help="批量运行的起始实例编号")
    parser.add_argument("--end", type=int, help="批量运行的结束实例编号（包含）")
    parser.add_argument("--time-limit", type=float, help="求解最长秒数；exact 默认每个阶段 3600 秒")
    parser.add_argument("--mip-gap", type=float, help="Gurobi 相对 MIP gap，仅 exact 有效，默认 0.01（1%）")
    parser.add_argument("--seed", type=int, default=None,
                        help="显式覆盖算法搜索种子；省略时读取所选算法定义的 seed 默认值，不改变数据生成种子")
    parser.add_argument("--seed-start", type=int,
                        help="每个选中实例的起始随机种子（包含），须同时提供 --seed-end")
    parser.add_argument("--seed-end", type=int,
                        help="每个选中实例的终止随机种子（包含），可与 --start/--end 组合")
    parser.add_argument("--metric-config-dir", type=Path,
                        help=f"固定评价基准目录，默认 data/{METRIC_CONFIG_DIR}")
    parser.add_argument("--quiet", action="store_true", help="关闭求解过程的终端日志")
    args = parser.parse_args()

    if args.instance is not None:
        if args.start is not None or args.end is not None:
            parser.error("--instance 不能与 --start/--end 同时使用。")
    elif args.start is None or args.end is None:
        parser.error("请使用 --instance，或同时提供 --start 和 --end。")
    elif args.start > args.end:
        parser.error("--start 不能大于 --end。")
    if args.time_limit is not None and (not math.isfinite(args.time_limit) or args.time_limit <= 0):
        parser.error("--time-limit 必须大于 0。")
    if args.mip_gap is not None and not 0 <= args.mip_gap <= 1:
        parser.error("--mip-gap 必须位于 [0, 1]。")
    if args.seed is not None and not 0 <= args.seed <= 2_000_000_000:
        parser.error("--seed 必须是 [0,2000000000] 范围内的整数。")
    if args.seed_start is not None or args.seed_end is not None:
        if args.seed_start is None or args.seed_end is None:
            parser.error("--seed-start 和 --seed-end 必须同时提供。")
        if args.seed is not None:
            parser.error("--seed 不能与 --seed-start/--seed-end 同时使用。")
        if not (0 <= args.seed_start <= 2_000_000_000 and 0 <= args.seed_end <= 2_000_000_000):
            parser.error("--seed-start 和 --seed-end 必须是 [0,2000000000] 范围内的整数。")
        if args.seed_start > args.seed_end:
            parser.error("--seed-start 不能大于 --seed-end。")
    return args


def selected_instances(args: argparse.Namespace) -> List[int]:
    """根据命令行参数生成需要运行的实例编号列表。"""

    if args.instance is not None:
        return [args.instance]
    return list(range(args.start, args.end + 1))


def load_solver(method: str):
    """只加载用户选择的求解器；RLHHA 历史命令别名均加载唯一的 rlhha 模块。"""

    if method == "exact":
        return solve_exact
    module_name = {
        "cpt-qlmopso": "cpt_qlmopso", "mopso": "mopso", "qlmopso": "qlmopso", "moead": "moead", "nsga2": "nsga2",
        "rlhha": "rlhha", "improve-rlhha": "rlhha", "improve_rlhha": "rlhha",
    }[method]
    module = importlib.import_module(f".{module_name}", __package__) if __package__ else importlib.import_module(module_name)
    return module.solve_instance


def main() -> int:
    """按实例和种子依次独立求解，将实验追加到对应实例的算法 CSV。"""

    args = parse_args()
    if args.method == "naga2":
        args.method = "nsga2"
    elif args.method in {"improve_rlhha", "improve-rlhha"}:
        args.method = "rlhha"
    catalog = load_catalog()
    instance_ids = selected_instances(args)
    unknown = [item for item in instance_ids if item not in catalog]
    if unknown:
        raise ValueError(f"实例编号不存在：{unknown}")

    solver = load_solver(args.method)
    default_seed = get_default_seed(solver)
    if args.seed_start is not None:
        # 包含起点和终点；每个种子都会重新调用求解器，不复用上一轮搜索状态。
        seeds = range(args.seed_start, args.seed_end + 1)
        print(f"随机种子区间：{args.seed_start}～{args.seed_end}（包含两端），每个实例 {len(seeds)} 次实验。")
    else:
        seeds = (args.seed,)
    print(f"实验计划：{len(instance_ids)} 个实例，每个实例 {len(seeds)} 个种子，"
          f"共 {len(instance_ids) * len(seeds)} 次实验。")
    # 实例优先：完成当前实例的全部种子后再进入下一个实例。
    runs = ((instance_id, seed) for instance_id in instance_ids for seed in seeds)
    failures = 0
    for instance_id, requested_seed in runs:
        row = catalog[instance_id]
        instance_path = PROJECT_ROOT / "data" / row["json_file"]
        suffix = {
            "exact": "",
            "cpt-qlmopso": "_cpt_qlmopso",
            "mopso": "_mopso",
            "qlmopso": "_qlmopso",
            "moead": "_moead",
            "nsga2": "_nsga2",
            "rlhha": "_rlhha",
        }[args.method]
        seed = resolve_seed(args.method, instance_id, requested_seed, default_seed=default_seed)
        run_name = f"ins_{instance_id:02d}{suffix}_seed{seed}"
        log_path = PROJECT_ROOT / "results" / "logs" / f"{run_name}.log"
        solution_path = PROJECT_ROOT / "results" / "solutions" / f"{args.method}.csv"
        config_dir = args.metric_config_dir if args.metric_config_dir is not None else PROJECT_ROOT / "data" / METRIC_CONFIG_DIR
        metric_config_path = config_dir / f"ins_{instance_id:02d}.json"
        print(f"\n开始使用 {args.method} 求解实例 {instance_id}: {instance_path.name}，seed={seed}")
        try:
            with instance_path.open(encoding="utf-8") as file:
                data_seed = json.load(file)["seed"]
            data = data_loader(instance_path)
            # 求解前校验固定配置，避免运行结束后才发现配置与数据不匹配。
            if args.method != "exact":
                config = load_or_create_config(metric_config_path, instance_id, data)
                if not config["calibrated"]:
                    print("GD 理想点尚未建立：SP/HV 独立计算，GD 暂报 NA；完整前沿仍正常保存。")
                if config.get("hv", {}).get("source") == "pending_pilot":
                    print("HV 共同边界尚未建立：HV 暂报 NA；收集多算法、多种子前沿后运行 python src/indicators.py --refresh-hv。")
                elif config.get("hv", {}).get("source") in {"pooled_front_extremes", "frozen_pooled_front_extremes"}:
                    if not config["hv"].get("multi_method_multi_seed"):
                        print("提示：当前 HV 预实验尚未覆盖多个方法和多个种子，补齐前沿后运行 --refresh-hv 统一更新并重评。")
            result = solver(
                instance_id=instance_id,
                data=data,
                log_path=log_path,
                solution_path=solution_path,
                time_limit=args.time_limit,
                mip_gap=args.mip_gap,
                show_console=not args.quiet,
                seed=seed,
                metric_config_path=metric_config_path,
                data_seed=data_seed,
            )
            objectives = result.get("objectives", {})
            z1 = objectives.get("z1_original_value")
            z1_prime = objectives.get("z1_prime_value")
            z2 = objectives.get("z2_operating_cost")
            z1_text = "无可行解" if z1 is None else f"{z1:.6f}"
            z1_prime_text = "不适用" if z1_prime is None and args.method != "exact" else (
                "无可行解" if z1_prime is None else f"{z1_prime:.6f}"
            )
            z2_text = "未求解" if z2 is None else f"{z2:.6f}"
            first_objective = f"Z1={z1_text}，Z1'={z1_prime_text}" if args.method == "exact" else f"Z1={z1_text}"
            print(f"实例 {instance_id} 完成：{result['status']}，{first_objective}，Z2={z2_text}")
            metrics = result["metrics"]
            sp_text = "NA" if metrics["SP"] is None else f"{metrics['SP']:.10g}"
            gd_text = "NA" if metrics["GD"] is None else f"{metrics['GD']:.10g}"
            hv_text = "NA" if metrics["HV"] is None else f"{metrics['HV']:.10g}"
            pareto_text = "NA" if metrics["pareto_size"] is None else str(metrics["pareto_size"])
            print(f"seed={result['seed']}，data_seed={data_seed}，SP={sp_text}，GD={gd_text}，HV={hv_text}，"
                  f"Pareto点数={pareto_text}，指标状态={metrics['metric_status']}")
            print(f"CSV 实验结果：{result['solution_path']}")
        except Exception as error:
            failures += 1
            print(f"实例 {instance_id}，seed={seed} 失败：{error}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
