"""验证经验理想点校准、手动覆盖及不重新求解的历史 CSV 重评。"""

from dataclasses import replace
from contextlib import redirect_stdout
import csv
import json
import io
import math
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.indicators import CSV_DIAGNOSTIC_FIELDS, calibrate_config, default_config, evaluate_front, reevaluate_saved_results
from src.model import data_loader
from src.result_io import pareto_metadata_path, save_run


ROOT = Path(__file__).resolve().parents[1]
from tests.legacy_solution_fixture import save_legacy_run as save_run


class SPGDReferenceTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def save_front(self, root, name="pilot", seed=19, method="moead", values=None):
        if values is None:
            values = [(0.900000001, 5), (0.8, 3), (0.5, 2)]
        front = [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in values]
        result = {"instance_id": 1, "seed": seed, "optimization_method": method,
                  "status": "HEURISTIC_COMPLETED", "pareto_front": front, "runtime_seconds": 1.23456789,
                  "objectives": {"z1_original_value": front[0].z1 if front else None,
                                 "z2_operating_cost": front[0].z2 if front else None}}
        save_run(result, self.data, root / f"results/logs/{name}.log", root / f"results/solutions/{name}.csv", data_seed=1)
        # 此测试组继续覆盖旧单次前沿的读取和重评；合并表由专用测试覆盖。
        combined = Path(result["pareto_path"])
        legacy = root / f"results/pareto/{name}.csv"
        legacy.write_bytes(combined.read_bytes())
        combined.unlink()
        pareto_metadata_path(combined).unlink()
        return legacy

    def test_pooled_extremes_means_and_method_seed_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save_front(root)
            second = self.save_front(root, "other", seed=2026, method="nsga2")
            config = calibrate_config(1, self.data, [first, second])
            self.assertEqual(config["ideal"], [0.9, 2])
            self.assertAlmostEqual(config["scale"], 10 / (0.1 + 0.2 + 0.5))
            self.assertEqual(config["calibration_points"], 3)
            self.assertEqual(config["calibration_methods"], ["moead", "nsga2"])
            self.assertEqual(config["calibration_seeds"], [19, 2026])
            self.assertEqual(config["ideal_source"], "empirical_pooled_extremes")
            manual = calibrate_config(1, self.data, [first], ideal=(1.0, 0))
            self.assertEqual(manual["ideal"], [1.0, 0])
            self.assertEqual(manual["ideal_source"], "manual")
            for invalid in ((0.8, 2), (1, 3), (math.nan, 0)):
                with self.subTest(ideal=invalid), self.assertRaises(ValueError):
                    calibrate_config(1, self.data, [first], ideal=invalid)

    def test_degenerate_zero_means_have_explicit_unit_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.save_front(Path(directory), values=[(1, 0)])
            config = calibrate_config(1, self.data, [path])
            self.assertEqual(config["scale"], 1)
            self.assertEqual(config["scale_rule"], "degenerate_unit_scale")
            metrics, _ = evaluate_front([SimpleNamespace(z1=1, z2=0, plan={"feasible": True})], config)
            self.assertEqual(metrics["GD"], 0)
            self.assertIsNone(metrics["SP"])

    def test_cli_manual_ideal_exclusive_output_and_existing_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.save_front(root)
            output = root / "pilot/ins_01.json"
            command = [sys.executable, "-B", "src/indicators.py", "--instance", "1", "--fronts", str(path),
                       "--output", str(output), "--ideal-z1", "1", "--ideal-z2", "0", "--reevaluate"]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            before = output.read_bytes()
            self.assertEqual(json.loads(before)["ideal_source"], "manual")
            completed = subprocess.run(command, cwd=ROOT, capture_output=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertEqual(output.read_bytes(), before)
            command = [sys.executable, "-B", "src/indicators.py", "--instance", "1", "--fronts", str(path),
                       "--config", str(output), "--reevaluate"]
            self.assertEqual(subprocess.run(command, cwd=ROOT, capture_output=True).returncode, 0)
            bad = [sys.executable, "-B", "src/indicators.py", "--instance", "1", "--fronts", str(path),
                   "--output", str(root / "bad.json"), "--ideal-z1", "1"]
            self.assertNotEqual(subprocess.run(bad, cwd=ROOT, capture_output=True).returncode, 0)
            self.assertFalse((root / "bad.json").exists())

    def test_history_reevaluation_recomputes_instead_of_renaming_old_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.save_front(root)
            solution = path.parent.parent / "solutions" / path.name
            shutil.copy2(solution.with_name("moead.csv"), solution)
            with solution.open(encoding="utf-8-sig", newline="") as file:
                original = next(csv.DictReader(file))
            legacy = {("HV" if key == "SP" else "SM" if key == "GD" else key): value for key, value in original.items()}
            legacy["HV"], legacy["SM"] = "12345", "67890"
            legacy.update(pareto_size="3", metric_config_id="old", metric_status="legacy", status="TIME_LIMIT")
            with solution.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(legacy))
                writer.writeheader()
                writer.writerow(legacy)
            log = root / "results/logs/pilot.log"
            with log.open("a", encoding="utf-8") as file:
                file.write("HV=12345\nSM=67890\n")
            raw_front = path.read_bytes()
            config = calibrate_config(1, self.data, [path])
            self.assertEqual(reevaluate_saved_results([path], config, self.data), 1)
            with solution.open(encoding="utf-8-sig", newline="") as file:
                updated = next(csv.DictReader(file))
            self.assertGreater(float(updated["HV"]), 0)
            self.assertNotEqual(updated["HV"], "12345")
            self.assertNotIn("SM", updated)
            self.assertTrue(CSV_DIAGNOSTIC_FIELDS.isdisjoint(updated))
            self.assertEqual(len(updated), 10)
            self.assertNotEqual(updated["SP"], "67890")
            self.assertNotEqual(updated["GD"], "12345")
            self.assertEqual(list(updated)[-3:], ["SP", "GD", "HV"])
            for key in (key for key in original if key not in {"SP", "GD", "HV"}):
                self.assertEqual(original[key], updated[key])
            self.assertEqual(path.read_bytes(), raw_front)
            self.assertNotIn("\nHV=12345", log.read_text(encoding="utf-8"))
            self.assertIn("\nHV=", log.read_text(encoding="utf-8"))
            self.assertIn("metric_reevaluated=true", log.read_text(encoding="utf-8"))
            self.assertIn("status=TIME_LIMIT", log.read_text(encoding="utf-8"))
            saved = solution.read_bytes()
            self.assertEqual(reevaluate_saved_results([path], config, self.data), 1)
            self.assertEqual(solution.read_bytes(), saved)
            self.assertIn("status=TIME_LIMIT", log.read_text(encoding="utf-8"))

    def test_bad_input_prevents_any_partial_history_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = self.save_front(root, "a_good")
            bad = self.save_front(root, "z_bad")
            config = calibrate_config(1, self.data, [good, bad])
            good_solution = root / "results/solutions/moead.csv"
            before = good_solution.read_bytes()
            with bad.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            rows[0]["data_signature"] = "wrong-problem-data"
            with bad.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                reevaluate_saved_results([good, bad], config, self.data)
            self.assertEqual(good_solution.read_bytes(), before)
            with self.assertRaises(ValueError):
                reevaluate_saved_results([good], config, replace(self.data, C2=0.3))
            self.assertEqual(reevaluate_saved_results([good], default_config(1, self.data), self.data), 1)
            with good_solution.open(encoding="utf-8-sig", newline="") as file:
                restored = next(csv.DictReader(file))
            self.assertNotEqual(restored["SP"], "NA")
            self.assertEqual(restored["GD"], "NA")
            self.assertTrue(CSV_DIAGNOSTIC_FIELDS.isdisjoint(restored))
            self.assertIn("metric_status=GD_PILOT_REQUIRED", (root / "results/logs/a_good.log").read_text(encoding="utf-8"))

    def test_cli_reevaluates_sp_without_any_pilot_configuration(self):
        from src import indicators
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.save_front(root)
            data = root / "data/instances"
            data.mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances/ins_01.json", data / "ins_01.json")
            argv = ["indicators.py", "--instance", "1", "--fronts", str(path), "--reevaluate"]
            stdout = io.StringIO()
            with patch.object(indicators, "__file__", str(root / "src/indicators.py")), \
                    patch.object(sys, "argv", argv), redirect_stdout(stdout):
                self.assertEqual(indicators.main(), 0)
            solution = root / "results/solutions/moead.csv"
            with solution.open(encoding="utf-8-sig", newline="") as file:
                row = next(csv.DictReader(file))
            self.assertNotEqual(row["SP"], "NA")
            self.assertEqual(row["GD"], "NA")
            self.assertIn("sp_scale_source=current_front_mean", (root / "results/logs/pilot.log").read_text(encoding="utf-8"))
            self.assertFalse((root / "data/metric_config_sp_gd/ins_01.json").exists())


if __name__ == "__main__":
    unittest.main()
