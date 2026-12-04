"""CSV 六位截断、不创建备份目录及行快照同步的回归测试。"""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from src.indicators import _write_csv, calibrate_hv_config, reevaluate_saved_results
from src.model import data_loader
from src.result_io import (
    format_csv_number, format_csv_row, read_pareto_runs, read_table, round_saved_results,
    save_run, solution_metadata_path, solution_record_location, write_table,
)


ROOT = Path(__file__).resolve().parents[1]


def write_raw(path, headers, rows):
    """构造未经过新格式化入口的历史 CSV。"""

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


class ResultPrecisionTests(unittest.TestCase):
    def save(self, root, *, individual=False):
        data = data_loader(ROOT / "data/instances/ins_01.json")
        values = [(0.912345678912, 5.987654321), (0.712345678912, 3.123456789)]
        result = {"instance_id": 1, "optimization_method": "nsga2", "seed": 2026,
                  "generations": 100, "run_started_at": "2026-11-04T14:30:55.123456+08:00",
                  "cpu_seconds": 12.123456789, "status": "HEURISTIC_COMPLETED",
                  "pareto_front": [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in values],
                  "objectives": {"z1_original_value": values[0][0], "z2_operating_cost": values[0][1]}}
        saved = save_run(result, data, root / "results/logs/nsga2.log", root / "results/solutions/nsga2.csv",
                         _individual_solution=individual)
        return saved, data

    def test_decimal_truncation_including_ties_exponents_and_negative_zero(self):
        cases = {"0.123456789": "0.123456", "0.12345675": "0.123456",
                 "-0.12345675": "-0.123456", "99.99999999": "99.999999",
                 "1.2345000": "1.2345", "-0.00000099": "0", "5e-7": "0",
                 "1e-6": "0.000001", "1e-12": "0", "1.23456789e2": "123.456789",
                 "999999999999999999999.123456789": "999999999999999999999.123456",
                 1.23456789: "1.234567", -1.23456789: "-1.234567"}
        for original, expected in cases.items():
            with self.subTest(original=original):
                self.assertEqual(format_csv_number(original), expected)
                self.assertEqual(format_csv_number(expected), expected)
        for value in (None, 2026, "2026", "NA", "2026-11-04 14:30", "nsga2", "ins_01/nsga2.csv"):
            self.assertEqual(format_csv_number(value), value)

    def test_save_truncates_both_csvs_without_changing_internal_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, _ = self.save(root)
            row = read_table(Path(result["solution_path"]))[0]
            front_row = read_pareto_runs(Path(result["pareto_path"]))[0]["rows"][0]
            self.assertEqual((row["Z1"], row["Z2"], row["CPU/s"]), ("0.912345", "5.987654", "12.123456"))
            self.assertEqual((front_row["Z1"], front_row["Z2"]), (row["Z1"], row["Z2"]))
            self.assertEqual(result["objectives"]["z1_original_value"], 0.912345678912)
            self.assertEqual(result["cpu_seconds"], 12.123456789)
            solution_record_location(root / "results/solutions", result["run_id"])
            self.assertFalse((root / "results/decimal_format_migration").exists())

    def test_legacy_writers_use_same_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, _ = self.save(root, individual=True)
            self.assertEqual(read_table(Path(result["solution_path"]))[0]["Z1"], "0.912345")
            row = read_table(Path(result["solution_path"]))[0]
            row["Z2"] = "3.987654321"
            path = root / "nsga2.csv"
            write_table(path, [row])
            self.assertEqual(read_table(path)[0]["Z2"], "3.987654")
            _write_csv(root / "metrics.csv", ["HV"], [{"HV": 1.123456789}])
            self.assertIn("1.123456", (root / "metrics.csv").read_text(encoding="utf-8-sig"))

    def test_text_identifiers_that_look_numeric_are_preserved(self):
        self.assertEqual(format_csv_row({"run_id": "123e45", "data_signature": "456e78", "HV": "1.123456789"}),
                         {"run_id": "123e45", "data_signature": "456e78", "HV": "1.123456"})

    def test_exact_prime_and_cost_are_also_truncated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = data_loader(ROOT / "data/instances/ins_01.json")
            result = {"instance_id": 1, "seed": 2026, "status": "OPTIMAL",
                      "stages": {key: {"status": "OPTIMAL", "objective_value": value} for key, value in
                                 (("z1_original", 0.912345678), ("z1_prime", 0.312345678), ("z2", 12.123456789))}}
            save_run(result, data, root / "results/logs/exact.log", root / "results/solutions/exact.csv")
            row = read_table(Path(result["solution_path"]))[0]
            self.assertEqual((row["Z1"], row["Z1_PRIME"], row["Z2"]), ("0.912345", "0.312345", "12.123456"))

    def test_history_missing_metadata_is_reported_without_recreating_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, _ = self.save(root)
            metadata = solution_metadata_path(Path(result["solution_path"]), result["run_id"])
            metadata.unlink()
            report = round_saved_results(root / "results")
            self.assertEqual(report["missing_indexed_files"], [
                {"run_id": result["run_id"], "missing_csv": False, "missing_metadata": True}])
            self.assertFalse(metadata.exists())

    def test_history_snapshot_sync_and_idempotence_without_backup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, data = self.save(root)
            path, front = Path(result["solution_path"]), Path(result["pareto_path"])
            row = read_table(path)[0]
            row.update(Z1="0.912345678912", Z2="5.987654321", SP="0.000000001", **{"CPU/s": "12.123456789"})
            with path.open(encoding="utf-8-sig", newline="") as file:
                headers = next(csv.reader(file))
            write_raw(path, headers, [{key: row["CPU/s"] if key == "CPU时间(秒)" else row[key] for key in headers}])
            meta = solution_metadata_path(path, result["run_id"])
            item = json.loads(meta.read_text(encoding="utf-8"))
            item["record"] = {key: value for key, value in row.items() if key not in {"SP", "GD", "HV"}}
            meta.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
            front_rows = read_pareto_runs(front)[0]["rows"]
            front_rows[0].update(Z1=row["Z1"], Z2=row["Z2"])
            write_raw(front, list(front_rows[0]), front_rows)
            indices = {file: file.read_bytes() for file in (root / "results").glob("*/index.csv")}
            report = round_saved_results(root / "results")
            self.assertEqual((report["updated_csv"], report["updated_metadata"]), (2, 1))
            self.assertEqual(report["decimal_places"], 6)
            self.assertIsNone(report["backup"])
            self.assertFalse((root / "results/decimal_format_migration").exists())
            self.assertEqual({file: file.read_bytes() for file in indices}, indices)
            self.assertEqual(read_table(path)[0]["SP"], "0")
            solution_record_location(root / "results/solutions", result["run_id"])
            self.assertEqual(round_saved_results(root / "results")["updated_csv"], 0)
            config = calibrate_hv_config(1, data, [front])
            self.assertEqual(reevaluate_saved_results([front], config, data), 1)
            row = read_table(path)[0]
            self.assertNotEqual(row["HV"], "NA")
            self.assertEqual(format_csv_number(row["HV"]), row["HV"])
            solution_record_location(root / "results/solutions", result["run_id"])

    def test_truncate_cli_and_legacy_alias_do_not_create_backup(self):
        for option in ("--truncate-results", "--round-results"):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary) / "results"
                path = directory / "solutions/ins_01/nsga2.csv"
                path.parent.mkdir(parents=True)
                write_raw(path, ["Z1", "Z2"], [{"Z1": "0.123456789", "Z2": "-1.23456789"}])
                completed = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "src/result_io.py"), option, "--directory", str(directory)],
                    check=True, capture_output=True, text=True, encoding="utf-8",
                )
                report = json.loads(completed.stdout)
                self.assertEqual(report["updated_csv"], 1)
                self.assertEqual(report["decimal_places"], 6)
                self.assertIsNone(report["backup"])
                with path.open(encoding="utf-8-sig", newline="") as file:
                    self.assertEqual(list(csv.DictReader(file)), [{"Z1": "0.123456", "Z2": "-1.234567"}])
                self.assertEqual({child.name for child in directory.iterdir()}, {"solutions"})

    def test_old_snapshot_accepts_only_original_or_exact_truncated_value(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, _ = self.save(root)
            path = Path(result["solution_path"])
            row = read_table(path)[0]
            row["Z1"] = "0.9123457"
            metadata = solution_metadata_path(path, result["run_id"])
            item = json.loads(metadata.read_text(encoding="utf-8"))
            item["record"]["Z1"] = row["Z1"]
            metadata.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
            write_raw(path, list(row), [row])
            solution_record_location(root / "results/solutions", result["run_id"])
            _write_csv(path, list(row), [row])
            self.assertEqual(read_table(path)[0]["Z1"], "0.912345")
            solution_record_location(root / "results/solutions", result["run_id"])
            row["Z1"] = "0.9123458"
            write_raw(path, list(row), [row])
            with self.assertRaisesRegex(ValueError, "原始数据行已改变"):
                solution_record_location(root / "results/solutions", result["run_id"])

    def test_history_rejects_edited_original_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, _ = self.save(root)
            path = Path(result["solution_path"])
            rows = read_table(path)
            rows[0]["Z1"] = "0.1"
            _write_csv(path, list(rows[0]), rows)
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "原始数据行已改变"):
                round_saved_results(root / "results")
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
