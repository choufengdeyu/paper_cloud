"""五算法 seed=1 参考前沿、最近点 GD 及批量统一重评的回归测试。"""

from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src import indicators
from src.indicators import (
    METRIC_CONFIG_DIR, REFERENCE_GD_DISTANCE, REFERENCE_METHODS, build_reference_config,
    evaluate_front, load_or_create_config, reference_generational_distance,
    refresh_reference_fronts, validate_config,
)
from src.model import data_loader
from src.result_io import pareto_metadata_path, read_table, save_run, solution_record_location


ROOT = Path(__file__).resolve().parents[1]
POINTS = {
    "rlhha": [(0.9, 5), (0.8, 3)],
    "mopso": [(0.85, 6), (0.7, 2)],
    "moead": [(0.9, 5), (0.6, 1)],
    "nsga2": [(0.95, 8), (0.5, 4)],
    "qlmopso": [(0.925, 7), (0.9, 5)],
}
EXPECTED = [(0.95, 8), (0.925, 7), (0.9, 5), (0.8, 3), (0.7, 2), (0.6, 1)]


class SeedOneReferenceTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def prepare(self, root):
        folder = root / "data/instances"
        folder.mkdir(parents=True)
        shutil.copy2(ROOT / "data/instances/ins_01.json", folder / "ins_01.json")

    def save(self, root, method="nsga2", seed=1, points=None, gen=100):
        points = POINTS[method] if points is None else points
        result = {"instance_id": 1, "optimization_method": method, "seed": seed, "generations": gen,
                  "run_started_at": "2026-11-14T10:30:55.123456+08:00", "cpu_seconds": 0.125,
                  "status": "HEURISTIC_COMPLETED",
                  "pareto_front": [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in points],
                  "objectives": {"z1_original_value": points[0][0] if points else None,
                                 "z2_operating_cost": points[0][1] if points else None}}
        return save_run(result, self.data, root / f"results/logs/{method}_{seed}_{gen}.log",
                        root / "results/solutions/unused.csv")

    def seed_one(self, root):
        self.prepare(root)
        return [self.save(root, method) for method in REFERENCE_METHODS]

    def test_nearest_reference_distance_is_mean_euclidean_not_ideal_or_rms(self):
        self.assertEqual(reference_generational_distance([(0, 1), (4, 3)], [(0, 0), (4, 0)]), 2)
        self.assertEqual(reference_generational_distance([(0, 0), (4, 0)], [(0, 0), (4, 0)]), 0)
        self.assertIsNone(reference_generational_distance([], [(0, 0)]))
        for points, reference in (([(0, math.nan)], [(0, 0)]), ([(0, 0)], [])):
            with self.assertRaises(ValueError):
                reference_generational_distance(points, reference)

    def test_reference_filters_dominated_duplicates_other_methods_and_other_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = self.seed_one(root)
            results.append(self.save(root, seed=2, points=[(0.99, 0.5)]))
            results.append(self.save(root, method="improve-rlhha", points=[(0.999, 0.1)]))
            config = build_reference_config(1, self.data, [Path(item["pareto_path"]) for item in results])
            self.assertEqual(config["reference_front"], [list(point) for point in EXPECTED])
            self.assertEqual(config["calibration_methods"], sorted(REFERENCE_METHODS))
            self.assertEqual(config["calibration_seeds"], [1])
            self.assertEqual(len(config["calibration_files"]), len(REFERENCE_METHODS))
            self.assertIsNone(config["ideal"])
            self.assertAlmostEqual(config["scale"], 26 / 1.125)
            self.assertEqual(config["hv"]["lower"], [0, 1])
            self.assertEqual(config["hv"]["upper"], [1, 8])

    def test_multiple_seed1_runs_are_merged_without_selecting_latest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = self.seed_one(root)
            results.append(self.save(root, "rlhha", points=[(0.99, 10)], gen=7))
            config = build_reference_config(1, self.data, [Path(item["pareto_path"]) for item in results])
            self.assertIn([0.99, 10], config["reference_front"])
            self.assertIn([0.95, 8], config["reference_front"])
            self.assertEqual(len(config["calibration_files"]), len(REFERENCE_METHODS) + 1)

    def test_hv_bounds_include_dominated_input_extremes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = self.seed_one(root)
            results.append(self.save(root, "mopso", points=[(0.1, 50)], gen=3))
            config = build_reference_config(1, self.data, [Path(item["pareto_path"]) for item in results])
            self.assertNotIn([0.1, 50], config["reference_front"])
            self.assertEqual(config["hv"]["upper"][1], 50)

    def test_reference_config_validation_and_zero_distance_to_itself(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = self.seed_one(root)
            config = build_reference_config(1, self.data, [Path(item["pareto_path"]) for item in results])
            validate_config(config, 1, self.data)
            values = [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in EXPECTED]
            metrics, _ = evaluate_front(values, config)
            self.assertEqual(metrics["GD"], 0)
            self.assertIsNotNone(metrics["SP"])
            for changes in ({"reference_front": []}, {"ideal": [1, 0]}, {"calibrated": False}, {"scale": 0}):
                invalid = {**deepcopy(config), **changes}
                with self.assertRaises(ValueError):
                    validate_config(invalid, 1, self.data)

    def test_missing_or_empty_method_is_not_replaced_with_another_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            results = [self.save(root, method) for method in REFERENCE_METHODS if method != "mopso"]
            results += [self.save(root, "mopso", seed=2), self.save(root, "mopso", points=[])]
            with self.assertRaisesRegex(ValueError, "mopso"):
                build_reference_config(1, self.data, [Path(item["pareto_path"]) for item in results])

    def test_batch_backs_up_and_updates_all_seeds_without_changing_raw_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = self.seed_one(root)
            results.append(self.save(root, seed=2, points=[(0.99, 0.5), (0.98, 0.4)]))
            before = {Path(item["solution_path"]): read_table(Path(item["solution_path"])) for item in results}
            fronts = {Path(item["pareto_path"]): Path(item["pareto_path"]).read_bytes() for item in results}
            indices = {path: path.read_bytes() for path in (root / "results").glob("*/index.csv")}
            report = refresh_reference_fronts(root)
            self.assertEqual(report["updated_fronts"], len(REFERENCE_METHODS) + 1)
            self.assertEqual(report["instances"][0]["reference_points"], len(EXPECTED))
            self.assertEqual(report["unreconstructed_rows"], 0)
            for path, old_rows in before.items():
                for old, new in zip(old_rows, read_table(path)):
                    self.assertEqual({key: value for key, value in old.items() if key not in {"SP", "GD", "HV"}},
                                     {key: value for key, value in new.items() if key not in {"SP", "GD", "HV"}})
                    self.assertNotEqual(new["GD"], "NA")
                    self.assertNotEqual(new["HV"], "NA")
                backup = Path(report["backup"]) / path.relative_to(root)
                self.assertEqual(read_table(backup), old_rows)
            self.assertTrue(all(path.read_bytes() == raw for path, raw in fronts.items()))
            self.assertTrue(all(path.read_bytes() == raw for path, raw in indices.items()))
            self.assertTrue((root / "results/reference_pareto/ins_01.csv").exists())
            config = load_or_create_config(root / "data" / METRIC_CONFIG_DIR / "ins_01.json", 1, self.data)
            self.assertEqual(config["gd_distance"], REFERENCE_GD_DISTANCE)
            self.assertEqual(config["reference_front"], [list(point) for point in EXPECTED])
            for result in results:
                solution_record_location(root / "results/solutions", result["run_id"])

    def test_incomplete_instance_leaves_existing_config_and_results_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            result = self.save(root)
            before = Path(result["solution_path"]).read_bytes()
            report = refresh_reference_fronts(root)
            self.assertEqual(report["updated_fronts"], 0)
            self.assertEqual(report["skipped_instances"][0]["missing_methods"], sorted(set(REFERENCE_METHODS) - {"nsga2"}))
            self.assertEqual(Path(result["solution_path"]).read_bytes(), before)
            self.assertFalse((root / "results/reference_pareto").exists())

    def test_unrecoverable_history_gets_na_not_old_metric_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.seed_one(root)
            unlinked = self.save(root, seed=3, points=[(0.9, 9), (0.8, 4)])
            pareto_metadata_path(Path(unlinked["pareto_path"])).unlink()
            report = refresh_reference_fronts(root)
            row = read_table(Path(unlinked["solution_path"]))[-1]
            self.assertEqual([row[name] for name in ("SP", "GD", "HV")], ["NA"] * 3)
            self.assertEqual((row["seed"], row["Z1"], row["Z2"]), ("3", "0.9", "9"))
            self.assertEqual(report["unreconstructed_rows"], 1)
            self.assertEqual(len(report["rejected_fronts"]), 1)

    def test_future_runs_use_saved_reference_not_their_own_front(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.seed_one(root)
            refresh_reference_fronts(root)
            future = self.save(root, seed=7, points=[(0.99, 0.5), (0.98, 0.4)])
            self.assertGreater(future["metrics"]["GD"], 0)
            row = read_table(Path(future["solution_path"]))[-1]
            self.assertNotEqual(row["GD"], "NA")
            self.assertEqual(future["objectives"]["z1_original_value"], 0.99)

    def test_cli_handles_single_instance_and_rejects_conflicting_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.seed_one(root)
            output = io.StringIO()
            with patch.object(indicators, "__file__", str(root / "src/indicators.py")), \
                    patch.object(sys, "argv", ["indicators.py", "--build-reference-fronts", "--instance", "1"]), \
                    redirect_stdout(output):
                self.assertEqual(indicators.main(), 0)
            self.assertIn(f"重评 {len(REFERENCE_METHODS)} 组", output.getvalue())
            with patch.object(sys, "argv", ["indicators.py", "--build-reference-fronts", "--refresh-hv"]), \
                    self.assertRaises(SystemExit):
                indicators.main()


if __name__ == "__main__":
    unittest.main()
