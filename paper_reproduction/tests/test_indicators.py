"""验证 SP/GD 公式、固定预实验基准、种子传递和跨算法统一保存。"""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import csv
import importlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.indicators import (
    CSV_DIAGNOSTIC_FIELDS, METRIC_CONFIG_DIR, calibrate_config, data_signature, default_config, evaluate_front,
    generational_distance, load_or_create_config, nondominated_points, scaled_points, spacing, spacing_scale, validate_config,
)
from src.model import data_loader
from src.result_io import format_csv_number, format_experiment_time, resolve_seed, save_run


ROOT = Path(__file__).resolve().parents[1]
from tests.legacy_solution_fixture import save_individual_run as save_run


def point(z1, z2, feasible=True):
    return SimpleNamespace(z1=z1, z2=z2, plan={"feasible": feasible})


class IndicatorTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def config(self):
        result = default_config(1, self.data)
        result.update(calibrated=True, source="frozen_pilot_fronts", version="test-manual-v1",
                      scale=10.0, ideal=[1.0, 0.0], ideal_source="manual")
        result["hv"].update(source="manual_fixed_bounds", lower=[0.0, 0.0], upper=[1.0, 1000.0])
        return result

    def test_gd_is_mean_euclidean_distance_to_one_ideal(self):
        # 两个距离为 5、12，按式 (63) 取均值，不取均方根或最近真实前沿距离。
        self.assertEqual(generational_distance([(3, 4), (0, 12)], (0, 0)), 8.5)
        self.assertEqual(generational_distance([(3, 4)], (0, 0)), 5)
        self.assertIsNone(generational_distance([], (0, 0)))
        for invalid in ([(math.nan, 1)], [(1, math.inf)]):
            with self.assertRaises(ValueError):
                generational_distance(invalid, (0, 0))
        with self.assertRaises(ValueError):
            generational_distance([], (math.inf, 0))

    def test_sp_uses_manhattan_nearest_neighbors_and_sample_denominator(self):
        # 最近邻距离为 2、2、4；采用欧氏距离或 n 分母都会得到不同答案。
        self.assertAlmostEqual(spacing([(0, 3), (1, 2), (3, 0)]), math.sqrt(4 / 3))
        self.assertEqual(spacing([(0, 0), (1, 1)]), 0)
        self.assertIsNone(spacing([]))
        self.assertIsNone(spacing([(0, 0)]))
        with self.assertRaises(ValueError):
            spacing([(math.nan, 0), (0, 0)])

    def test_scaling_only_changes_indicator_coordinates(self):
        points = [(0.9, 5), (0.8, 3), (0.5, 2)]
        original = deepcopy(points)
        for actual, expected in zip(scaled_points(points, 10), [(1, 5), (2, 3), (5, 2)]):
            self.assertAlmostEqual(actual[0], expected[0])
            self.assertEqual(actual[1], expected[1])
        self.assertEqual(points, original)
        for invalid in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                scaled_points(points, invalid)

    def test_filtering_respects_mixed_objective_directions(self):
        values = [point(0.9, 5), point(0.8, 3), point(0.5, 2), point(0.8, 4),
                  point(0.9, 5), point(1, 0, False), point(math.nan, 0), point(1, math.inf)]
        original = deepcopy(values)
        self.assertEqual(nondominated_points(values), [(0.9, 5), (0.8, 3), (0.5, 2)])
        metrics, front = evaluate_front(values, self.config())
        self.assertAlmostEqual(metrics["SP"], math.sqrt(1 / 3))
        self.assertAlmostEqual(metrics["GD"], (math.sqrt(26) + math.sqrt(13) + math.sqrt(29)) / 3)
        self.assertEqual(list(metrics)[:3], ["SP", "GD", "HV"])
        self.assertGreater(metrics["HV"], 0)
        self.assertEqual(metrics["pareto_size"], 3)
        self.assertEqual(metrics["metric_status"], "OK")
        self.assertEqual(len(front), 3)
        # 原始对象的目标值和可行性不因最终评价而改变。
        self.assertEqual([(item.z1, item.z2, item.plan) for item in values[:6]],
                         [(item.z1, item.z2, item.plan) for item in original[:6]])

    def test_empty_small_pending_and_exceeded_ideal_have_explicit_status(self):
        for values in ([], [point(1, 0, False)]):
            metrics, _ = evaluate_front(values, self.config())
            self.assertIsNone(metrics["SP"])
            self.assertIsNone(metrics["GD"])
            self.assertEqual(metrics["metric_status"], "NO_FEASIBLE_FRONT")
        metrics, _ = evaluate_front([point(0.9, 5), point(0.8, 3)], self.config())
        self.assertEqual(metrics["SP"], 0)
        self.assertIsNotNone(metrics["GD"])
        self.assertEqual(metrics["metric_status"], "SP_TWO_POINTS")
        metrics, _ = evaluate_front([point(0.9, 5)], self.config())
        self.assertIsNone(metrics["SP"])
        self.assertAlmostEqual(metrics["GD"], math.sqrt(26))
        self.assertEqual(metrics["metric_status"], "SP_INSUFFICIENT_POINTS")
        metrics, _ = evaluate_front([point(0.9, 5)], default_config(1, self.data))
        self.assertEqual((metrics["SP"], metrics["GD"], metrics["metric_status"]),
                         (None, None, "SP_INSUFFICIENT_POINTS;GD_PILOT_REQUIRED;HV_PILOT_REQUIRED"))
        config = self.config()
        config["ideal"] = [0.85, 0]
        metrics, front = evaluate_front([point(0.9, 5), point(0.8, 3)], config)
        self.assertIsNotNone(metrics["SP"])
        self.assertIsNotNone(metrics["GD"])
        self.assertAlmostEqual(metrics["GD"], (math.hypot(-0.5, 5) + math.hypot(0.5, 3)) / 2)
        self.assertEqual(metrics["metric_status"], "IDEAL_POINT_EXCEEDED")
        self.assertEqual(front[0], (0.9, 5))

    def test_sp_is_available_without_ideal_or_pilot_config(self):
        values = [point(0.9, 5), point(0.8, 3), point(0.5, 2)]
        pending = default_config(1, self.data)
        # 当前前沿 k=12.5，最近邻曼哈顿距离为 3.25、3.25、4.75。
        with patch("src.indicators.generational_distance", side_effect=AssertionError("SP 不应调用 GD")):
            metrics, front = evaluate_front(values, pending)
        self.assertAlmostEqual(spacing_scale(front, pending), 12.5)
        self.assertAlmostEqual(metrics["SP"], math.sqrt(0.75))
        self.assertIsNone(metrics["GD"])
        self.assertEqual(metrics["metric_status"], "GD_PILOT_REQUIRED;HV_PILOT_REQUIRED")
        self.assertIsNone(pending["scale"])
        self.assertIsNone(pending["ideal"])
        metrics, _ = evaluate_front(values[:2], pending)
        self.assertEqual(metrics["SP"], 0)
        self.assertEqual(metrics["metric_status"], "SP_TWO_POINTS;GD_PILOT_REQUIRED;HV_PILOT_REQUIRED")

    def test_fixed_sp_scale_does_not_require_gd_ideal(self):
        values = [point(0.9, 5), point(0.8, 3), point(0.5, 2)]
        scale_only = default_config(1, self.data)
        scale_only["scale"] = 10
        validate_config(scale_only, 1, self.data)
        without_ideal, _ = evaluate_front(values, scale_only)
        with_ideal, _ = evaluate_front(values, self.config())
        other_ideal = self.config()
        other_ideal["ideal"] = [0.95, 1]
        changed, _ = evaluate_front(values, other_ideal)
        self.assertAlmostEqual(without_ideal["SP"], math.sqrt(1 / 3))
        self.assertEqual(without_ideal["SP"], with_ideal["SP"])
        self.assertEqual(changed["SP"], with_ideal["SP"])
        self.assertIsNone(without_ideal["GD"])

    def test_data_signature_excludes_solver_settings_but_detects_problem_changes(self):
        self.assertEqual(data_signature(self.data), data_signature(replace(self.data, time_limit=5, mip_gap=0.5)))
        self.assertNotEqual(data_signature(self.data), data_signature(replace(self.data, C1=1)))
        shuffled = replace(self.data, D=dict(reversed(list(self.data.D.items()))))
        self.assertEqual(data_signature(self.data), data_signature(shuffled))

    def test_config_is_frozen_and_rejects_mismatched_data(self):
        rng_state, original = random.getstate(), deepcopy(self.data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ins_01.json"
            config = load_or_create_config(path, 1, self.data)
            self.assertFalse(config["calibrated"])
            self.assertFalse(path.exists())
            path.write_text(json.dumps(self.config()), encoding="utf-8")
            before = path.read_bytes()
            for values in ([point(0.9, 1)], [point(0.1, 100)]):
                evaluate_front(values, load_or_create_config(path, 1, self.data))
            self.assertEqual(before, path.read_bytes())
            with self.assertRaisesRegex(ValueError, "问题数据已改变"):
                load_or_create_config(path, 1, replace(self.data, C2=0.3))
            self.assertEqual(before, path.read_bytes())
        self.assertEqual(random.getstate(), rng_state)
        self.assertEqual(self.data, original)

    def test_config_validation_and_version_fingerprints(self):
        for changes in ({"instance_id": 2}, {"schema_version": 1}, {"sp_distance": "euclidean"},
                        {"scale": 0}, {"scale": math.inf}, {"ideal": [1, math.nan]},
                        {"metrics": ["GD", "SP"]}, {"ideal_source": "pretend_true_front"},
                        {"calibrated": False, "source": "pending_pilot"}):
            config = self.config()
            config.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config(config, 1, self.data)
        first = evaluate_front([point(0.9, 5)], self.config())[0]
        modified = self.config()
        modified["scale"] = 20
        second = evaluate_front([point(0.9, 5)], modified)[0]
        self.assertNotEqual(first["metric_config_id"], second["metric_config_id"])

    def test_seed_defaults_and_explicit_override(self):
        for method in ("exact", "cpt-qlmopso", "nsga2", "rlhha", "rlhha", "mopso", "moead"):
            for instance_id in (1, 2, 30):
                self.assertEqual(resolve_seed(method, instance_id, None), 2026)
                for explicit_seed in (0, 19, 2026):
                    self.assertEqual(resolve_seed(method, instance_id, explicit_seed), explicit_seed)
        for invalid in (-1, 2_000_000_001, 1.5, True):
            with self.assertRaises(ValueError):
                resolve_seed("moead", 1, invalid)

    def test_cli_seed_default_and_override_for_all_methods(self):
        from src.run_experiments import parse_args
        for method in ("exact", "cpt-qlmopso", "nsga2", "naga2", "rlhha",
                       "rlhha", "rlhha", "mopso", "moead"):
            for explicit_seed in (None, 0, 19):
                argv = ["run_experiments.py", "--method", method, "--instance", "1"]
                if explicit_seed is not None:
                    argv.extend(["--seed", str(explicit_seed)])
                with self.subTest(method=method, seed=explicit_seed), patch.object(sys, "argv", argv):
                    self.assertEqual(parse_args().seed, explicit_seed)

    def test_all_heuristic_wrappers_use_one_seed_and_one_metric_frame(self):
        cases = (("cpt_qlmopso", "CPTQLMOPSO", {"particles": 8, "iterations": 3}),
                 ("mopso", "MOPSO", {"particles": 8, "iterations": 3}),
                 ("nsga2", "NSGA2", {"population_size": 8, "generations": 3}),
                 ("moead", "MOEAD", {"population_size": 8, "generations": 3}),
                 ("rlhha", "RLHHA", {"population_size": 8, "generations": 3}),
                 ("rlhha", "RLHHA", {"population_size": 8, "generations": 3}))
        with tempfile.TemporaryDirectory() as directory:
            root, config_ids = Path(directory), set()
            config_path = root / f"data/{METRIC_CONFIG_DIR}/ins_01.json"
            config_path.parent.mkdir(parents=True)
            config_path.write_text(json.dumps(self.config()), encoding="utf-8")
            for name, class_name, kwargs in cases:
                with self.subTest(algorithm=name):
                    module = importlib.import_module("src." + name)
                    outcome = getattr(module, class_name)(self.data, seed=19, **kwargs).solve()
                    original = deepcopy(outcome)
                    with patch.object(module, class_name, return_value=SimpleNamespace(solve=lambda limit: outcome)) as factory:
                        result = module.solve_instance(1, self.data, root / f"results/logs/{name}.log",
                                                       root / f"results/solutions/{name}.csv", seed=19,
                                                       metric_config_path=config_path, data_seed=1, show_console=False)
                    factory.assert_called_once_with(self.data, seed=19)
                    self.assertEqual(outcome, original)
                    expected, _ = evaluate_front(outcome.get("archive", outcome.get("pareto_front")),
                                                 load_or_create_config(config_path, 1, self.data))
                    self.assertEqual(result["metrics"], expected)
                    config_ids.add(result["metrics"]["metric_config_id"])
                    with Path(result["solution_path"]).open(encoding="utf-8-sig", newline="") as file:
                        row = next(csv.DictReader(file))
                    self.assertEqual((row["seed"], result["data_seed"]), ("19", 1))
                    self.assertGreaterEqual(float(row["CPU时间(秒)"]), 0)
                    self.assertEqual(row["Experiment Time"], format_experiment_time(result["run_started_at"]))
                    self.assertEqual(row["GD"], str(format_csv_number(expected["GD"])))
                    self.assertEqual(row["HV"], str(format_csv_number(expected["HV"])))
                    self.assertTrue(CSV_DIAGNOSTIC_FIELDS.isdisjoint(row))
                    self.assertEqual(len(row), 11)
                    self.assertNotIn("SM", row)
                    self.assertTrue(Path(result["pareto_path"]).exists())
            self.assertEqual(len(config_ids), 1)

    def test_exact_results_do_not_form_a_fake_front(self):
        stages = {name: {"status": status, "objective_value": value, "runtime_seconds": 1}
                  for name, value, status in (("z1_original", 0.9, "OPTIMAL"),
                                               ("z1_prime", 0.3, "OPTIMAL"), ("z2", 4, "TIME_LIMIT"))}
        result = {"instance_id": 1, "seed": 19, "status": "TIME_LIMIT", "stages": stages}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_run(result, self.data, root / "results/logs/exact.log", root / "results/solutions/exact.csv")
            with Path(result["solution_path"]).open(encoding="utf-8-sig", newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual((row["SP"], row["GD"], row["HV"]), ("NA", "NA", "NA"))
            self.assertTrue(CSV_DIAGNOSTIC_FIELDS.isdisjoint(row))
            self.assertEqual(len(row), 11)
            self.assertEqual(row["Z1_PRIME"], "0.3")
            self.assertEqual(row["Z2"], "NA")
            self.assertEqual(result["metrics"]["metric_status"], "NOT_APPLICABLE_NO_PARETO_FRONT")
            self.assertFalse((root / "results/pareto").exists())
            # 精确法的基础日志只保存本次元数据，重复保存不能累积上次的摘要。
            save_run(result, self.data, root / "results/logs/exact.log", root / "results/solutions/exact.csv")
            log = (root / "results/logs/exact.log").read_text(encoding="utf-8")
            self.assertEqual(log.count("seed=19\n"), 1)
            self.assertIn("status=TIME_LIMIT", log)
            self.assertIn("metric_status=NOT_APPLICABLE_NO_PARETO_FRONT", log)

    def test_direct_api_uses_same_default_data_config_as_cli(self):
        result = {"instance_id": 1, "seed": 2026, "optimization_method": "moead", "status": "HEURISTIC_COMPLETED",
                  "pareto_front": [point(0.9, 5), point(0.8, 3), point(0.5, 2)], "runtime_seconds": 1,
                  "objectives": {"z1_original_value": 0.9, "z2_operating_cost": 5}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data" / METRIC_CONFIG_DIR / "ins_01.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(self.config()), encoding="utf-8")
            save_run(result, self.data, root / "results/logs/api.log", root / "results/solutions/api.csv")
            self.assertEqual(result["metric_config_path"], str(path.resolve()))
            self.assertEqual(result["metrics"], evaluate_front(result["pareto_front"], self.config())[0])

    def test_calibration_reads_saved_precision_fronts_and_rejects_other_problem_data(self):
        result = {"instance_id": 1, "seed": 19, "optimization_method": "moead", "status": "HEURISTIC_COMPLETED",
                  "pareto_front": [point(0.900000001, 5), point(0.8, 3), point(0.5, 2)],
                  "runtime_seconds": 1, "objectives": {"z1_original_value": 0.900000001, "z2_operating_cost": 5}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_run(result, self.data, root / "results/logs/test.log", root / "results/solutions/test.csv")
            path = Path(result["pareto_path"])
            config = calibrate_config(1, self.data, [path])
            self.assertEqual(config["ideal"], [0.9, 2])
            self.assertAlmostEqual(config["scale"], 10 / (0.1 + 0.2 + 0.5))
            self.assertEqual(config["ideal_source"], "empirical_pooled_extremes")
            self.assertEqual(config["source"], "frozen_pilot_fronts")
            validate_config(config, 1, self.data)
            with self.assertRaisesRegex(ValueError, "不匹配"):
                calibrate_config(1, replace(self.data, C2=0.3), [path])
            with self.assertRaises(ValueError):
                calibrate_config(1, self.data, [])
            command = [sys.executable, "-B", "src/indicators.py", "--instance", "1", "--fronts",
                       str(path), "--output", str(root / "pilot/ins_01.json")]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            completed = subprocess.run(command, cwd=ROOT, capture_output=True)
            self.assertNotEqual(completed.returncode, 0)

    def test_cli_shows_seed_metrics_and_supports_custom_config(self):
        from src import run_experiments as runner
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "data/instances", root / "data/instances")
            shutil.copy2(ROOT / "data/instances.csv", root / "data/instances.csv")
            custom = root / "pilot"
            custom.mkdir()
            (custom / "ins_01.json").write_text(json.dumps(self.config()), encoding="utf-8")
            stdout = io.StringIO()
            argv = ["run_experiments.py", "--method", "moead", "--instance", "1", "--seed", "19",
                    "--time-limit", "0.03", "--metric-config-dir", str(custom), "--quiet"]
            with patch.object(runner, "PROJECT_ROOT", root), patch.object(runner, "CATALOG_PATH", root / "data/instances.csv"), \
                    patch.object(sys, "argv", argv), redirect_stdout(stdout):
                self.assertEqual(runner.main(), 0)
            output = stdout.getvalue()
            for text in ("seed=19", "data_seed=1", "SP=", "GD=", "HV=", "moead.csv"):
                self.assertIn(text, output)
            self.assertNotIn("SM=", output)
            self.assertFalse((root / f"data/{METRIC_CONFIG_DIR}/ins_01.json").exists())

    def test_cli_without_config_reports_sp_but_not_gd(self):
        from src import run_experiments as runner
        from src.moead import MOEAD
        outcome = MOEAD(self.data, population_size=8, generations=3, seed=19).solve()
        self.assertGreaterEqual(len(outcome["pareto_front"]), 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "data/instances", root / "data/instances")
            shutil.copy2(ROOT / "data/instances.csv", root / "data/instances.csv")
            argv = ["run_experiments.py", "--method", "moead", "--instance", "1", "--seed", "19", "--quiet"]
            stdout = io.StringIO()
            with patch.object(runner, "PROJECT_ROOT", root), patch.object(runner, "CATALOG_PATH", root / "data/instances.csv"), \
                    patch("src.moead.MOEAD", return_value=SimpleNamespace(solve=lambda limit: outcome)), \
                    patch.object(sys, "argv", argv), redirect_stdout(stdout):
                self.assertEqual(runner.main(), 0)
            output = stdout.getvalue()
            self.assertIn("GD=NA", output)
            self.assertNotIn("SP=NA", output)
            path = root / "results/solutions/ins_01/moead.csv"
            with path.open(encoding="utf-8-sig", newline="") as file:
                saved = next(csv.DictReader(file))
            self.assertNotEqual(saved["SP"], "NA")
            self.assertEqual(saved["GD"], "NA")
            self.assertEqual(len(saved), 11)
            self.assertEqual(saved["HV"], "NA")
            self.assertIn("HV_PILOT_REQUIRED", output)
            self.assertTrue(CSV_DIAGNOSTIC_FIELDS.isdisjoint(saved))
            log = (root / "results/logs/ins_01_moead_seed19.log").read_text(encoding="utf-8")
            self.assertIn("sp_scale_source=current_front_mean", log)
            self.assertIn("pareto_size=", log)
            self.assertIn("metric_config_id=", log)
            self.assertIn("metric_status=GD_PILOT_REQUIRED", log)
            self.assertIn("status=HEURISTIC_COMPLETED", log)
            self.assertFalse((root / f"data/{METRIC_CONFIG_DIR}/ins_01.json").exists())


if __name__ == "__main__":
    unittest.main()
