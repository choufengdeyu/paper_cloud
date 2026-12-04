"""验证双目标 Pareto 档案及其折中点的完整保存和一致性。"""

import csv
import importlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.indicators import calibrate_hv_config, data_signature
from src.model import data_loader
from src.result_io import format_csv_number, format_experiment_time, save_run
from src.schedule_evaluator import Evaluation


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("cpt-qlmopso", "cpt_qlmopso", "CPTQLMOPSO", {"particles": 8, "iterations": 3}),
    ("mopso", "mopso", "MOPSO", {"particles": 8, "iterations": 3}),
    ("nsga2", "nsga2", "NSGA2", {"population_size": 8, "generations": 3}),
    ("moead", "moead", "MOEAD", {"population_size": 8, "generations": 3}),
    ("rlhha", "rlhha", "RLHHA", {"population_size": 8, "generations": 3}),
)


def point(z1, z2, feasible=True, position=None):
    return Evaluation([] if position is None else list(position), z1, z2, {"feasible": feasible})


class ParetoOutputTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def test_every_algorithm_uses_both_objectives_for_dominance(self):
        for method, name, class_name, _ in CASES:
            cls = getattr(importlib.import_module("src." + name), class_name)
            with self.subTest(method=method):
                # Z1 更优而 Z2 更差时互不支配，不能退化为只看其中一个目标。
                self.assertFalse(cls._dominates(point(0.9, 9), point(0.7, 7)))
                self.assertFalse(cls._dominates(point(0.7, 7), point(0.9, 9)))
                self.assertTrue(cls._dominates(point(0.9, 5), point(0.7, 7)))

    def test_all_methods_save_the_front_and_exactly_one_member_as_compromise(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method, name, class_name, options in CASES:
                module = importlib.import_module("src." + name)
                cls = getattr(module, class_name)
                with self.subTest(method=method):
                    outcome = cls(self.data, seed=19, **options).solve()
                    front = outcome.get("pareto_front", outcome.get("archive"))
                    selected = outcome["selected"]
                    self.assertTrue(front)
                    self.assertIn(selected, front)
                    self.assertTrue(all(item.plan["feasible"] and math.isfinite(item.z1)
                                        and math.isfinite(item.z2) for item in front))
                    expected = {(item.z1, item.z2) for item in front}
                    self.assertEqual(len(expected), len(front))
                    self.assertFalse(any(cls._dominates(left, right) for left in front for right in front))
                    log = root / f"results/logs/ins_01_{name}_seed19.log"
                    with patch.object(cls, "solve", return_value=outcome):
                        result = module.solve_instance(1, self.data, log, root / "results/solutions/unused.csv",
                                                       seed=19, show_console=False)
                    self.assertEqual(Path(result["solution_path"]), root / f"results/solutions/ins_01/{method}.csv")
                    self.assertEqual(Path(result["pareto_path"]).parent, root / f"results/pareto/ins_01/{method}")
                    self.assertRegex(Path(result["pareto_path"]).name, r"^seed19_gen\d+_\d{8}-\d{6}\.csv$")
                    with Path(result["pareto_path"]).open(encoding="utf-8-sig", newline="") as file:
                        reader = csv.DictReader(file)
                        front_rows = list(reader)
                        self.assertEqual(reader.fieldnames, ["Experiment Time", "instance_id", "method", "seed", "Z1", "Z2"])
                        self.assertTrue(all(row["Experiment Time"] == format_experiment_time(result["run_started_at"])
                                            for row in front_rows))
                        points = [(float(row["Z1"]), float(row["Z2"])) for row in front_rows]
                    self.assertEqual(set(points), {tuple(float(format_csv_number(value)) for value in pair) for pair in expected})
                    self.assertEqual(len(points), len(expected))
                    with Path(result["solution_path"]).open(encoding="utf-8-sig", newline="") as file:
                        rows = list(csv.DictReader(file))
                    self.assertEqual(len(rows), 1)
                    pair = (float(rows[0]["Z1"]), float(rows[0]["Z2"]))
                    self.assertEqual(pair, tuple(float(format_csv_number(value)) for value in (selected.z1, selected.z2)))
                    self.assertEqual(points[result["selected_pareto_row"] - 1], pair)
                    self.assertNotIn("selected_pareto_row", rows[0])
                    self.assertIn(f"selected_pareto_row={result['selected_pareto_row']}", log.read_text(encoding="utf-8"))

    def test_front_time_remains_visible_when_summary_time_is_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = {"instance_id": 1, "optimization_method": "nsga2", "seed": 19,
                      "status": "HEURISTIC_COMPLETED", "pareto_front": [point(0.9, 9), point(0.7, 5)],
                      "run_started_at": "2026-11-03T09:27:43+08:00",
                      "objectives": {"z1_original_value": 0.9, "z2_operating_cost": 9}}
            log = root / "results/logs/run.log"
            with patch("src.result_io.SHOW_EXPERIMENT_TIME", False):
                save_run(result, self.data, log, root / "results/solutions/nsga2.csv")
            with Path(result["pareto_path"]).open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames[0], "Experiment Time")
                self.assertNotIn("data_signature", reader.fieldnames)
                self.assertEqual([row["Experiment Time"] for row in reader], ["2026-11-03 09:27"] * 2)
            with Path(result["solution_path"]).open(encoding="utf-8-sig", newline="") as file:
                self.assertNotIn("Experiment Time", csv.DictReader(file).fieldnames)
            text = log.read_text(encoding="utf-8")
            self.assertIn("run_started_at=2026-11-03T09:27:43+08:00", text)
            self.assertIn("data_signature=" + data_signature(self.data), text)

    def test_new_front_checks_log_signature_and_legacy_front_remains_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = {"instance_id": 1, "optimization_method": "nsga2", "seed": 19,
                      "status": "HEURISTIC_COMPLETED", "pareto_front": [point(0.9, 9), point(0.7, 5)],
                      "objectives": {"z1_original_value": 0.9, "z2_operating_cost": 9}}
            log = root / "results/logs/run.log"
            save_run(result, self.data, log, root / "results/solutions/nsga2.csv")
            # 单独保留旧单次文件，继续验证没有运行索引时的日志兼容路径。
            path = root / "results/pareto/legacy.csv"
            path.write_bytes(Path(result["pareto_path"]).read_bytes())
            legacy_log_path = root / "results/logs/legacy.log"
            legacy_log_path.write_bytes(log.read_bytes())
            log = legacy_log_path
            expected = calibrate_hv_config(1, self.data, [path])["hv"]
            text = log.read_text(encoding="utf-8")
            # 兼容迁移后的历史前沿：旧日志只有完整评价配置，没有独立签名行。
            legacy_log = "\n".join(line for line in text.splitlines() if not line.startswith("data_signature="))
            log.write_text(legacy_log, encoding="utf-8")
            self.assertEqual(calibrate_hv_config(1, self.data, [path])["hv"], expected)
            metadata = dict(line.split("=", 1) for line in legacy_log.splitlines() if "=" in line)
            config = json.loads(metadata["final_metric_config"])
            config["data_signature"] = "wrong-problem-data"
            log.write_text("final_metric_config=" + json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不匹配"):
                calibrate_hv_config(1, self.data, [path])
            log.unlink()
            with self.assertRaisesRegex(ValueError, "缺少数据签名"):
                calibrate_hv_config(1, self.data, [path])
            # 旧 CSV 自带签名时不依赖日志，Z1/Z2 的完整字符串精度仍保留。
            with path.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["instance_id", "method", "seed", "data_signature", "Z1", "Z2"])
                writer.writerows([[1, "nsga2", 19, data_signature(self.data), z1, z2] for z1, z2 in [(0.9, 9), (0.7, 5)]])
            legacy = calibrate_hv_config(1, self.data, [path])["hv"]
            for key in ("lower", "upper", "calibration_points"):
                self.assertEqual(legacy[key], expected[key])

    def test_archives_reject_invalid_nonfinite_dominated_and_duplicate_points(self):
        items = [point(0.9, 9), point(0.7, 7), point(0.6, 10), point(0.9, 9),
                 point(1.0, 0, False), point(math.inf, 0), point(0.9, math.nan)]
        expected = {(0.9, 9), (0.7, 7)}
        for method, name, class_name, options in CASES:
            module = importlib.import_module("src." + name)
            solver = getattr(module, class_name)(self.data, seed=19, **options)
            with self.subTest(method=method):
                if method == "moead":
                    front = []
                    for item in items:
                        front = solver._update_archive(front, item)
                elif method == "mopso":
                    front = solver._update_archive([], items)
                elif method == "cpt-qlmopso":
                    front = solver._archive([], items)
                elif method == "nsga2":
                    solver.population_size = len(items)
                    with patch.object(solver, "_evaluate", side_effect=items):
                        front = solver.solve(time_limit=0)["pareto_front"]
                else:
                    front = solver._archive(items)
                self.assertEqual({(item.z1, item.z2) for item in front}, expected)
                self.assertEqual(len(front), len(expected))

    def test_particle_swarms_can_recover_when_initial_archive_is_empty(self):
        for name, class_name in (("cpt_qlmopso", "CPTQLMOPSO"), ("mopso", "MOPSO")):
            cls = getattr(importlib.import_module("src." + name), class_name)
            solver = cls(self.data, particles=2, iterations=1, seed=19)
            position = [(low + high) / 2 for low, high in zip(solver.lower, solver.upper)]
            invalid, valid = point(0, 1e12, False, position), point(0.8, 5, True, position)
            with self.subTest(method=name), patch.object(solver, "_evaluate", side_effect=[invalid, invalid, valid, valid]):
                outcome = solver.solve()
                self.assertEqual(outcome["archive"], [valid])
                self.assertEqual(outcome["selected"], valid)

    def test_no_feasible_solution_is_not_selected_as_a_compromise(self):
        for name, class_name, kwargs in (("cpt_qlmopso", "CPTQLMOPSO", {"particles": 2, "iterations": 1}),
                                         ("mopso", "MOPSO", {"particles": 2, "iterations": 1}),
                                         ("nsga2", "NSGA2", {"population_size": 2, "generations": 1})):
            cls = getattr(importlib.import_module("src." + name), class_name)
            solver = cls(self.data, seed=19, **kwargs)
            invalid = point(0, 1e12, False)
            with self.subTest(method=name), patch.object(solver, "_evaluate", return_value=invalid), \
                    self.assertRaisesRegex(ValueError, "未找到可行 Pareto 解"):
                solver.solve(time_limit=0)

    def test_save_rejects_a_pair_assembled_from_different_front_points(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for selected in ((0.9, 5), (0.5, 10), (None, None)):
                result = {"instance_id": 1, "optimization_method": "nsga2", "seed": 19,
                          "status": "HEURISTIC_COMPLETED", "pareto_front": [point(0.9, 9), point(0.7, 5)],
                          "objectives": {"z1_original_value": selected[0], "z2_operating_cost": selected[1]}}
                with self.subTest(selected=selected), self.assertRaisesRegex(ValueError, "不属于.*Pareto"):
                    save_run(result, self.data, root / "results/logs/run.log", root / "results/solutions/nsga2.csv")
                self.assertFalse((root / "results/solutions/nsga2.csv").exists())
                self.assertFalse((root / "results/pareto/run.csv").exists())


if __name__ == "__main__":
    unittest.main()
