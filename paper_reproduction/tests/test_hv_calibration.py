"""联合前沿 HV 边界更新、专项重评、备份和历史数据保护测试。"""

from copy import deepcopy
from contextlib import redirect_stdout
import csv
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

from src.indicators import (
    METRIC_CONFIG_DIR, calibrate_hv_config, default_config, evaluate_front,
    freeze_project_hv, refresh_project_hv, reevaluate_saved_results,
)
from src.model import data_loader
from src.result_io import append_result, format_csv_number, read_table, save_run


ROOT = Path(__file__).resolve().parents[1]
from tests.legacy_solution_fixture import save_legacy_run as save_run


class HVCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def save_front(self, root, name, seed=19, method="moead", points=None):
        values = points if points is not None else [(0.9, 5), (0.7, 3)]
        front = [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in values]
        result = {"instance_id": 1, "seed": seed, "optimization_method": method,
                  "status": "HEURISTIC_COMPLETED", "pareto_front": front,
                  "run_started_at": "2026-11-02T12:00:19+08:00", "cpu_seconds": 0.25,
                  "objectives": {"z1_original_value": front[0].z1, "z2_operating_cost": front[0].z2}}
        save_run(result, self.data, root / f"results/logs/{name}.log", root / "results/solutions/unused.csv")
        return Path(result["pareto_path"])

    def test_pooled_range_covers_all_input_fronts_and_preserves_sp_gd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save_front(root, "ins_01_a_seed19")
            second = self.save_front(root, "ins_01_b_seed20", 20, "nsga2", [(0.8, 8), (0.6, 6)])
            base = default_config(1, self.data)
            base.update(scale=13.0, ideal=[1.0, 0.0], calibrated=True,
                        source="frozen_pilot_fronts", ideal_source="manual")
            before = deepcopy(base)
            config = calibrate_hv_config(1, self.data, [second, first, first], base)
            self.assertEqual(base, before)
            self.assertEqual({key: value for key, value in config.items() if key != "hv"},
                             {key: value for key, value in base.items() if key != "hv"})
            self.assertEqual(config["hv"]["lower"], [0.0, 3.0])
            self.assertEqual(config["hv"]["upper"], [1.0, 8.0])
            self.assertEqual(config["hv"]["reference_point"], [1.1, 1.1])
            self.assertEqual(config["hv"]["objective_transform"], ["1-Z1", "Z2"])
            self.assertEqual(config["hv"]["normalization"], "z2_minmax")
            self.assertEqual(config["hv"]["calibration_points"], 4)
            self.assertEqual(config["hv"]["calibration_methods"], ["moead", "nsga2"])
            self.assertEqual(config["hv"]["calibration_seeds"], [19, 20])
            self.assertTrue(config["hv"]["multi_method_multi_seed"])
            self.assertEqual(len(config["hv"]["calibration_sha256"]), 2)

    def test_frame_does_not_resize_for_new_runs_or_out_of_range_points(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.save_front(root, "ins_01_a_seed19")
            config = calibrate_hv_config(1, self.data, [path])
            before = deepcopy(config)
            values = [SimpleNamespace(z1=0.9, z2=100, plan={"feasible": True})]
            metrics, _ = evaluate_front(values, config)
            self.assertIsNone(metrics["HV"])
            self.assertIn("HV_REFERENCE_OUT_OF_RANGE", metrics["metric_status"])
            self.assertEqual(config, before)
            values[0].z1, values[0].z2 = 0.95, 2
            self.assertIsNotNone(evaluate_front(values, config)[0]["HV"])
            self.assertEqual(config, before)

    def test_z1_sample_range_never_changes_hv_and_only_z2_is_minmax_scaled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save_front(root, "ins_01_a_seed19", points=[(0.9, 5), (0.7, 3)])
            second = self.save_front(root, "ins_01_b_seed20", 20, "nsga2", [(0.99, 5), (0.1, 3)])
            narrow = calibrate_hv_config(1, self.data, [first])
            wide = calibrate_hv_config(1, self.data, [second])
            values = [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True})
                      for z1, z2 in [(0.85, 4), (0.75, 3)]]
            # 坐标严格为 (0.15,0.5)、(0.25,0)，r=(1.1,1.1)。
            # 面积为 0.95*0.6 + 0.85*0.5 = 0.995，不受校准集 Z1 极值影响。
            for config in (narrow, wide):
                self.assertEqual(config["hv"]["lower"], [0.0, 3.0])
                self.assertEqual(config["hv"]["upper"], [1.0, 5.0])
                self.assertAlmostEqual(evaluate_front(values, config)[0]["HV"], 0.995)

    def test_constant_axes_have_explicit_fixed_fallback_and_missing_pilot_is_na(self):
        pending = default_config(1, self.data)
        values = [SimpleNamespace(z1=0.9, z2=5, plan={"feasible": True})]
        self.assertIsNone(evaluate_front(values, pending)[0]["HV"])
        with tempfile.TemporaryDirectory() as directory:
            path = self.save_front(Path(directory), "ins_01_a_seed19", points=[(0.9, 5)])
            config = calibrate_hv_config(1, self.data, [path])
            self.assertEqual(config["hv"]["degenerate_axes"], [1])
            self.assertFalse(config["hv"]["multi_method_multi_seed"])
            self.assertAlmostEqual(evaluate_front(values, config)[0]["HV"], 1.1)

    def test_hv_only_and_dry_run_preserve_all_other_values_and_log_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.save_front(root, "ins_01_a_seed19")
            table = root / "results/solutions/moead.csv"
            # 用原始 CSV 写入已计算的旧 SP/GD，验证不会被 HV 重评覆盖。
            with table.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                headers, rows = reader.fieldnames, list(reader)
            rows[0]["SP"], rows[0]["GD"] = "123.45000", "987.65000"
            with table.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows)
            log = root / "results/logs/ins_01_a_seed19.log"
            before_table, before_log, before_front = table.read_bytes(), log.read_bytes(), path.read_bytes()
            config = calibrate_hv_config(1, self.data, [path])
            self.assertEqual(reevaluate_saved_results([path], config, self.data, ("HV",), dry_run=True), 1)
            self.assertEqual((table.read_bytes(), log.read_bytes()), (before_table, before_log))
            reevaluate_saved_results([path], config, self.data, ("HV",))
            after = read_table(table)[0]
            for key, value in rows[0].items():
                if key != "HV":
                    self.assertEqual(after[key], format_csv_number(value))
            self.assertGreater(float(after["HV"]), 0)
            self.assertEqual(path.read_bytes(), before_front)
            self.assertIn("metric_reevaluated_fields=HV", log.read_text(encoding="utf-8"))

    def test_stale_logged_row_uses_only_unique_matching_run_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.save_front(root, "ins_01_a_seed19")
            log = root / "results/logs/ins_01_a_seed19.log"
            log.write_text(log.read_text(encoding="utf-8").replace("solution_row=1", "solution_row=999"), encoding="utf-8")
            config = calibrate_hv_config(1, self.data, [path])
            reevaluate_saved_results([path], config, self.data, ("HV",))
            self.assertIn("solution_row=1", log.read_text(encoding="utf-8"))
            table = root / "results/solutions/moead.csv"
            append_result(table, read_table(table)[0])
            log.write_text(log.read_text(encoding="utf-8").replace("solution_row=1", "solution_row=999"), encoding="utf-8")
            before = table.read_bytes()
            with self.assertRaisesRegex(ValueError, "无法唯一定位"):
                reevaluate_saved_results([path], config, self.data, ("HV",))
            self.assertEqual(table.read_bytes(), before)

    def test_batch_refresh_backs_up_and_includes_new_fronts_on_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data/instances"
            data.mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances/ins_01.json", data / "ins_01.json")
            first = self.save_front(root, "ins_01_a_seed19")
            second = self.save_front(root, "ins_01_b_seed20", 20, "nsga2", [(0.8, 8), (0.6, 6)])
            table = root / "results/solutions/moead.csv"
            append_result(table, {**read_table(table)[0], "seed": "99", "HV": "1.20999"})
            before = read_table(table)
            exact = table.with_name("exact.csv")
            exact.write_text("user_owned_exact_file\n", encoding="utf-8")
            original = exact.read_bytes()
            report = freeze_project_hv(root)
            self.assertEqual(report["updated_fronts"], 2)
            self.assertEqual(report["unmatched_fronts"], [])
            self.assertEqual(exact.read_bytes(), original)
            self.assertEqual(read_table(table)[1]["HV"], "NA")
            self.assertEqual({k: v for k, v in read_table(table)[0].items() if k != "HV"},
                             {k: v for k, v in before[0].items() if k != "HV"})
            self.assertTrue((Path(report["backup"]) / "results/solutions/moead.csv").exists())
            self.assertTrue(Path(report["report_path"]).exists())
            config_path = root / "data" / METRIC_CONFIG_DIR / "ins_01.json"
            previous = config_path.read_bytes()
            old_hv = float(read_table(table)[0]["HV"])
            self.save_front(root, "ins_01_c_seed21", 21, "mopso", [(0.95, 100), (0.6, 1)])
            repeated = refresh_project_hv(root)
            self.assertNotEqual(config_path.read_bytes(), previous)
            self.assertEqual(repeated["updated_fronts"], 3)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["hv"]["lower"], [0.0, 1.0])
            self.assertEqual(config["hv"]["upper"], [1.0, 100.0])
            self.assertEqual(config["hv"]["reference_point"], [1.1, 1.1])
            self.assertEqual(config["hv"]["calibration_methods"], ["moead", "mopso", "nsga2"])
            self.assertEqual(config["hv"]["calibration_seeds"], [19, 20, 21])
            self.assertEqual(len(config["hv"]["calibration_files"]), 3)
            self.assertEqual(config["hv"]["calibration_points"], 6)
            self.assertNotEqual(float(read_table(table)[0]["HV"]), old_hv)
            for method in ("moead", "nsga2", "mopso"):
                self.assertTrue(math.isfinite(float(read_table(root / f"results/solutions/{method}.csv")[0]["HV"])))
            self.assertEqual(read_table(table)[1]["HV"], "NA")
            backed_config = Path(repeated["backup"]) / "data" / METRIC_CONFIG_DIR / "ins_01.json"
            self.assertEqual(backed_config.read_bytes(), previous)
            self.assertEqual(exact.read_bytes(), original)
            self.assertEqual({k: v for k, v in read_table(table)[0].items() if k != "HV"},
                             {k: v for k, v in before[0].items() if k != "HV"})
            unchanged = config_path.read_bytes()
            refresh_project_hv(root)
            self.assertEqual(config_path.read_bytes(), unchanged)

    def test_cli_refresh_and_single_instance_hv_only_preserve_gd_state(self):
        from src import indicators
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data/instances"
            data.mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances/ins_01.json", data / "ins_01.json")
            first = self.save_front(root, "ins_01_a_seed19")
            self.save_front(root, "ins_01_b_seed20", 20, "nsga2", [(0.8, 8), (0.6, 6)])
            with patch.object(indicators, "__file__", str(root / "src/indicators.py")), \
                    patch.object(sys, "argv", ["indicators.py", "--refresh-hv"]), redirect_stdout(io.StringIO()):
                self.assertEqual(indicators.main(), 0)
            output = root / "data/hv_v2/ins_01.json"
            argv = ["indicators.py", "--instance", "1", "--fronts", str(first),
                    "--hv-only", "--output", str(output), "--reevaluate"]
            with patch.object(indicators, "__file__", str(root / "src/indicators.py")), \
                    patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                self.assertEqual(indicators.main(), 0)
            config = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(config["calibrated"])
            self.assertIsNone(config["ideal"])
            self.assertEqual(config["hv"]["source"], "pooled_front_extremes")
            saved = output.read_bytes()
            with patch.object(indicators, "__file__", str(root / "src/indicators.py")), \
                    patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), self.assertRaises(FileExistsError):
                indicators.main()
            self.assertEqual(output.read_bytes(), saved)

    def test_explicit_reference_change_backs_up_old_reference_without_changing_bounds(self):
        from src import indicators
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data/instances"
            data.mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances/ins_01.json", data / "ins_01.json")
            self.save_front(root, "ins_01_a_seed19")
            self.save_front(root, "ins_01_b_seed20", 20, "nsga2", [(0.8, 8), (0.6, 6)])
            first = freeze_project_hv(root, reference_point=(1.01, 1.01))
            path = root / "data" / METRIC_CONFIG_DIR / "ins_01.json"
            before = json.loads(path.read_text(encoding="utf-8"))
            old_rows = read_table(root / "results/solutions/moead.csv")
            argv = ["indicators.py", "--freeze-hv", "--hv-reference", "1.1", "1.1"]
            with patch.object(indicators, "__file__", str(root / "src/indicators.py")), \
                    patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                self.assertEqual(indicators.main(), 0)
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(after["hv"]["reference_point"], [1.1, 1.1])
            self.assertEqual(after["hv"]["reference_rule"], "fixed_10_percent_normalized_margin")
            for key, value in before["hv"].items():
                if key not in {"reference_point", "reference_rule"}:
                    self.assertEqual(after["hv"][key], value)
            rows = read_table(root / "results/solutions/moead.csv")
            self.assertGreater(float(rows[0]["HV"]), float(old_rows[0]["HV"]))
            self.assertEqual({k: v for k, v in rows[0].items() if k != "HV"},
                             {k: v for k, v in old_rows[0].items() if k != "HV"})
            reports = sorted((root / "results/hv_recalibration").glob("*/report.json"))
            report = json.loads(reports[-1].read_text(encoding="utf-8"))
            self.assertNotEqual(report["report_path"], first["report_path"])
            backed = Path(report["backup"]) / "data" / METRIC_CONFIG_DIR / "ins_01.json"
            self.assertEqual(json.loads(backed.read_text(encoding="utf-8")), before)
            frozen = path.read_bytes()
            freeze_project_hv(root)
            self.assertEqual(path.read_bytes(), frozen)

    def test_invalid_reference_does_not_modify_any_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for reference in ((1.0, 1.01), (math.nan, 1.01), (1.01, math.inf), (1.01,)):
                with self.subTest(reference=reference), self.assertRaises(ValueError):
                    freeze_project_hv(root, reference_point=reference)
                self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
