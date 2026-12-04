"""固定 seed=1 基准的全种子评价、实例隔离和旧日志证据恢复测试。"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src import indicators
from src.indicators import METRIC_CONFIG_DIR, REFERENCE_METHODS, evaluate_all_seeds, refresh_reference_fronts, _write_csv
from src.model import data_loader
from src.result_io import (CSV_DECIMAL_PLACES, SOLUTION_INDEX_COLUMNS, pareto_metadata_path, read_solution_index, read_table,
                           save_run, solution_metadata_path)
from tests.test_seed1_reference_front import POINTS


ROOT = Path(__file__).resolve().parents[1]


class AllSeedEvaluationTests(unittest.TestCase):
    def prepare(self, root, instances=(1,)):
        folder = root / "data/instances"
        folder.mkdir(parents=True)
        for instance in instances:
            shutil.copy2(ROOT / f"data/instances/ins_{instance:02d}.json", folder / f"ins_{instance:02d}.json")

    def save(self, root, method="nsga2", seed=1, instance=1, points=None):
        points = POINTS[method] if points is None else points
        data = data_loader(root / f"data/instances/ins_{instance:02d}.json")
        result = {"instance_id": instance, "optimization_method": method, "seed": seed, "generations": 100,
                  "run_started_at": "2026-11-14T12:30:55.123456+08:00", "cpu_seconds": 0.125,
                  "status": "HEURISTIC_COMPLETED",
                  "pareto_front": [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in points],
                  "objectives": {"z1_original_value": points[0][0] if points else None,
                                 "z2_operating_cost": points[0][1] if points else None}}
        log = root / f"results/logs/ins_{instance:02d}_{method.replace('-', '_')}_seed{seed}.log"
        return save_run(result, data, log, root / "results/solutions/unused.csv")

    def seed_one(self, root, instance=1, factor=1):
        return [self.save(root, method, instance=instance, points=[(z1, factor*z2) for z1, z2 in POINTS[method]])
                for method in REFERENCE_METHODS]

    def test_frozen_legacy_reference_configuration_remains_readable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            self.seed_one(root)
            refresh_reference_fronts(root)
            path = root / "data" / METRIC_CONFIG_DIR / "ins_01.json"
            config = json.loads(path.read_text(encoding="utf-8"))
            config["calibration_methods"] = ["improve-rlhha", "mopso", "moead", "nsga2"]
            path.write_text(json.dumps(config), encoding="utf-8")
            before = path.read_bytes()
            report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], len(REFERENCE_METHODS))
            self.assertEqual(report["skipped_instances"], [])
            self.assertEqual(path.read_bytes(), before)

    def drop_metadata(self, result, *, front=True, solution=True):
        if front:
            pareto_metadata_path(Path(result["pareto_path"])).unlink()
        if solution:
            solution_metadata_path(Path(result["solution_path"]), result["run_id"]).unlink()

    def clear_metrics(self, result):
        path = Path(result["solution_path"])
        rows = read_table(path)
        rows[result["solution_row"]-1].update(SP="NA", GD="NA", HV="NA")
        _write_csv(path, list(rows[0]), rows)

    def test_all_methods_other_seeds_reuse_unchanged_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            self.seed_one(root)
            refresh_reference_fronts(root)
            protected = [root / f"data/{METRIC_CONFIG_DIR}/ins_01.json", root / "results/reference_pareto/ins_01.csv"]
            raw = {path: path.read_bytes() for path in protected}
            others = [self.save(root, method, seed=seed, points=[(0.99, 0.5), (0.98, 0.4)])
                      for method in REFERENCE_METHODS for seed in (2, 7)]
            for result in others:
                self.clear_metrics(result)
            with patch.object(indicators, "build_reference_config", side_effect=AssertionError("不应重建基准")):
                report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], 3 * len(REFERENCE_METHODS))
            self.assertEqual(report["invalidated_rows"], 0)
            self.assertEqual(report["operation"], "evaluate_all_seeds")
            self.assertTrue(all(path.read_bytes() == original for path, original in raw.items()))
            for method in REFERENCE_METHODS:
                self.assertEqual(report["instances"][0]["evaluated_seeds"][method], [1, 2, 7])
            for result in others:
                row = read_table(Path(result["solution_path"]))[result["solution_row"]-1]
                self.assertGreater(float(row["GD"]), 0)
                self.assertNotEqual(row["HV"], "NA")

    def test_can_evaluate_after_seed1_input_fronts_were_archived(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            original = self.seed_one(root)
            refresh_reference_fronts(root)
            for result in original:
                Path(result["pareto_path"]).unlink()
                pareto_metadata_path(Path(result["pareto_path"])).unlink()
            for method in REFERENCE_METHODS:
                self.save(root, method, seed=2)
            report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], len(REFERENCE_METHODS))
            self.assertEqual(report["skipped_instances"], [])

    def test_matching_logs_recover_all_algorithms_without_recreating_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            self.seed_one(root)
            refresh_reference_fronts(root)
            others = [self.save(root, method, seed=2) for method in REFERENCE_METHODS]
            for result in others:
                self.clear_metrics(result)
                self.drop_metadata(result)
            report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], 2 * len(REFERENCE_METHODS))
            self.assertEqual(report["indexed_evidence_recoveries"], len(REFERENCE_METHODS))
            for result in others:
                self.assertFalse(pareto_metadata_path(Path(result["pareto_path"])).exists())
                self.assertFalse(solution_metadata_path(Path(result["solution_path"]), result["run_id"]).exists())
                self.assertNotEqual(read_table(Path(result["solution_path"]))[-1]["GD"], "NA")

    def test_pareto_metadata_can_supply_evidence_when_only_solution_metadata_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            self.seed_one(root)
            refresh_reference_fronts(root)
            result = self.save(root, seed=2)
            self.drop_metadata(result, front=False)
            report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], len(REFERENCE_METHODS) + 1)
            self.assertEqual(report["indexed_evidence_recoveries"], 1)

    def test_invalid_log_id_signature_time_or_objective_cannot_be_used_to_guess_a_row(self):
        cases = {"id": "pareto_run_id=another_run", "signature": "data_signature=wrong",
                 "time": "run_started_at=2026-11-14T12:31:00+08:00", "objective": None}
        for case, change in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.prepare(root)
                self.seed_one(root)
                refresh_reference_fronts(root)
                result = self.save(root, seed=2)
                self.clear_metrics(result)
                self.drop_metadata(result)
                if change is not None:
                    with (root / "results/logs/ins_01_nsga2_seed2.log").open("a", encoding="utf-8") as file:
                        file.write("\n" + change + "\n")
                else:
                    path = Path(result["solution_path"])
                    rows = read_table(path)
                    rows[-1]["Z1"] = "0.123"
                    _write_csv(path, list(rows[0]), rows)
                before = Path(result["solution_path"]).read_bytes()
                report = evaluate_all_seeds(root)
                self.assertEqual(report["updated_fronts"], len(REFERENCE_METHODS))
                self.assertEqual(len(report["rejected_fronts"]), 1)
                self.assertEqual(Path(result["solution_path"]).read_bytes(), before)

    def test_existing_original_row_snapshot_cannot_be_bypassed_with_log_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            self.seed_one(root)
            refresh_reference_fronts(root)
            result = self.save(root, seed=2)
            self.drop_metadata(result, solution=False)
            path = Path(result["solution_path"])
            rows = read_table(path)
            rows[-1]["Z1"] = "0.123"
            _write_csv(path, list(rows[0]), rows)
            report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], len(REFERENCE_METHODS))
            self.assertIn("原始数据行已改变", report["rejected_fronts"][0]["reason"])

    def test_instance_reference_frames_remain_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root, (1, 2))
            self.seed_one(root, 1)
            self.seed_one(root, 2, factor=10)
            refresh_reference_fronts(root)
            first = self.save(root, seed=2, instance=1, points=[(0.99, 0.5)])
            second = self.save(root, seed=2, instance=2, points=[(0.99, 5)])
            report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], 2 * len(REFERENCE_METHODS) + 2)
            one = float(read_table(Path(first["solution_path"]))[-1]["GD"])
            two = float(read_table(Path(second["solution_path"]))[-1]["GD"])
            # 两个 CSV 值分别截断后，十倍关系的误差上界为 (10+1) 个末位单位。
            self.assertAlmostEqual(two, 10*one, delta=11*10**-CSV_DECIMAL_PLACES)

    def test_missing_reference_is_not_implicitly_rebuilt_from_target_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            result = self.save(root, seed=2)
            before = Path(result["solution_path"]).read_bytes()
            report = evaluate_all_seeds(root)
            self.assertEqual(report["updated_fronts"], 0)
            self.assertIn("尚未建立", report["skipped_instances"][0]["reason"])
            self.assertEqual(Path(result["solution_path"]).read_bytes(), before)

    def test_cli_all_seed_mode_and_single_instance_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.prepare(root)
            self.seed_one(root)
            refresh_reference_fronts(root)
            self.save(root, seed=2)
            output = io.StringIO()
            with patch.object(indicators, "__file__", str(root / "src/indicators.py")), \
                    patch.object(sys, "argv", ["indicators.py", "--evaluate-all-seeds", "--instance", "1"]), \
                    redirect_stdout(output):
                self.assertEqual(indicators.main(), 0)
            self.assertIn("已复用 1 个", output.getvalue())
            self.assertIn(f"重评 {len(REFERENCE_METHODS) + 1} 组", output.getvalue())

    def test_index_resolves_each_unique_solution_path_once_and_still_rejects_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "solutions"
            entries = [{"run_id": f"run_{i}", "Experiment Time": "NA", "instance_id": 1,
                        "method": "nsga2", "seed": i, "gen": 100, "solution_row": i+1,
                        "solution_path": name, "pareto_path": "NA"}
                       for i, name in enumerate(("ins_01/nsga2.csv", "ins_01/nsga2.csv", "ins_01/mopso.csv"))]
            _write_csv(directory / "index.csv", SOLUTION_INDEX_COLUMNS, entries)
            original = Path.resolve
            calls = []
            def tracked(path, *args, **kwargs):
                calls.append(path)
                return original(path, *args, **kwargs)
            with patch.object(Path, "resolve", new=tracked):
                self.assertEqual(len(read_solution_index(directory)), 3)
            self.assertEqual(len([path for path in calls if path.suffix == ".csv"]), 2)
            entries[-1]["solution_path"] = "../outside.csv"
            _write_csv(directory / "index.csv", SOLUTION_INDEX_COLUMNS, entries)
            with self.assertRaisesRegex(ValueError, "超出 solutions"):
                read_solution_index(directory)


if __name__ == "__main__":
    unittest.main()
