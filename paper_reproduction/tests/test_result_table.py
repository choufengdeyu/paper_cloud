"""按算法汇总、历史迁移及精确定位重评的回归测试。"""

from copy import deepcopy
import csv
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.indicators import default_config, reevaluate_saved_results
from src.model import data_loader
from src.result_io import (
    EXACT_RESULT_COLUMNS, RESULT_COLUMNS, algorithm_csv, append_result, finish_run, format_experiment_time, migrate_solutions,
    format_csv_number, read_pareto_runs, read_table, save_run, start_run, write_table,
)


ROOT = Path(__file__).resolve().parents[1]
from tests.legacy_solution_fixture import save_legacy_run as save_run


class ResultTableTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def save(self, root, name, instance=1, seed=19, method="nsga2", empty=False):
        front = [] if empty else [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True})
                                 for z1, z2 in ((0.9, 5), (0.8, 3), (0.5, 2))]
        result = {"instance_id": instance, "optimization_method": method, "seed": seed,
                  "run_started_at": f"2026-11-01T12:00:{int(name):02d}+08:00", "cpu_seconds": 0.25,
                  "runtime_seconds": 99, "status": "HEURISTIC_COMPLETED", "pareto_front": front,
                  "objectives": {"z1_original_value": 0.9, "z2_operating_cost": 5}}
        return save_run(result, self.data, root / f"results/logs/{name}.log", root / f"results/solutions/{name}.csv")

    def test_all_instances_seeds_and_repeated_runs_share_one_algorithm_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, instance, seed in (("01", 1, 19), ("02", 2, 19), ("03", 1, 20), ("04", 1, 19)):
                self.save(root, name, instance, seed)
            self.save(root, "05", method="moead")
            folder = root / "results/solutions"
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ["moead.csv", "nsga2.csv"])
            rows = read_table(folder / "nsga2.csv")
            self.assertEqual(len(rows), 4)
            self.assertEqual(list(rows[0]), RESULT_COLUMNS)
            self.assertEqual([(row["instance_id"], row["seed"]) for row in rows], [("1", "19"), ("2", "19"), ("1", "20"), ("1", "19")])
            self.assertTrue(all(row["CPU/s"] == "0.25" for row in rows))
            files = list((root / "results/pareto").glob("ins_*/*/*.csv"))
            self.assertEqual(len(files), 5)
            self.assertEqual(sum(len(read_pareto_runs(path)) for path in files), 5)

    def test_clock_uses_process_cpu_not_elapsed_solver_runtime(self):
        with patch("src.result_io.time.process_time", side_effect=[12.0, 12.25]):
            clock = start_run()
            result = finish_run({"runtime_seconds": 99}, clock)
        self.assertEqual(result["cpu_seconds"], 0.25)
        self.assertEqual(result["runtime_seconds"], 99)
        self.assertIsNotNone(datetime.fromisoformat(result["run_started_at"]).tzinfo)

    def test_exact_records_independent_prime_value_immediately_after_z1(self):
        for status, value in (("OPTIMAL", 0.3), ("TIME_LIMIT", 0.4),
                              ("NUMERICAL_VIOLATION", 0.5), ("INFEASIBLE", None), (None, None)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                stages = {"z1_original": {"status": "OPTIMAL", "objective_value": 0.9},
                          "z2": {"status": "OPTIMAL", "objective_value": 2.0}}
                if status is not None:
                    stages["z1_prime"] = {"status": status, "objective_value": value}
                result = {"instance_id": 1, "seed": 2026, "status": status or "INCOMPLETE", "stages": stages}
                saved = save_run(result, self.data, root / "results/logs/exact.log",
                                 root / "results/solutions/exact.csv")
                row = read_table(Path(saved["solution_path"]))[0]
                self.assertEqual(list(row), EXACT_RESULT_COLUMNS)
                self.assertEqual(list(row)[4:7], ["Z1", "Z1_PRIME", "Z2"])
                self.assertEqual((row["Z1"], row["Z2"]), ("0.9", "2"))
                self.assertEqual(row["Z1_PRIME"], "0.3" if status == "OPTIMAL" else "NA")
                self.assertEqual((row["SP"], row["GD"], row["HV"]), ("NA", "NA", "NA"))
                self.assertFalse((root / "results/pareto").exists())

    def test_exact_old_table_is_upgraded_without_changing_previous_values(self):
        for show_time in (True, False):
            with self.subTest(show_time=show_time), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "exact.csv"
                old = dict(zip(RESULT_COLUMNS, ["2026-11-01 12:00", "1", "exact", "19", "0.9000",
                                               "2.180054", "NA", "NA", "NA", "0.50"]))
                with path.open("w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
                    writer.writeheader()
                    writer.writerow(old)
                new = {**old, "instance_id": "2", "Z1_PRIME": "0.30000"}
                with patch("src.result_io.SHOW_EXPERIMENT_TIME", show_time):
                    self.assertEqual(append_result(path, new), 2)
                    self.assertEqual(append_result(path, {**new, "Z1_PRIME": "0.40000"}), 3)
                rows = read_table(path)
                expected_headers = EXACT_RESULT_COLUMNS if show_time else EXACT_RESULT_COLUMNS[1:]
                self.assertEqual(list(rows[0]), expected_headers)
                self.assertEqual([row["Z1_PRIME"] for row in rows], ["NA", "0.3", "0.4"])
                for name in expected_headers:
                    if name != "Z1_PRIME":
                        self.assertEqual(rows[0][name], format_csv_number(old[name]))

    def test_existing_exact_prime_column_keeps_its_spelling_and_formats_decimals(self):
        for prime_name in ("Z1_PRIME", "Z1_prime"):
            with self.subTest(prime_name=prime_name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "exact.csv"
                headers = [prime_name if name == "Z1_PRIME" else name for name in EXACT_RESULT_COLUMNS]
                values = ["2026-11-01 12:00", "1", "exact", "19", "0.9000", "0.30000",
                          "2.180054", "NA", "NA", "NA", "0.50"]
                with path.open("w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(headers)
                    writer.writerow(values)
                old = read_table(path)[0]
                append_result(path, {**old, "instance_id": "2", "Z1_PRIME": "0.4"})
                self.assertEqual(read_table(path)[0], {key: format_csv_number(value) for key, value in old.items()})
                with path.open(encoding="utf-8-sig", newline="") as file:
                    self.assertEqual(next(csv.reader(file)), headers)

    def test_legacy_time_headers_are_preserved_during_append_and_reevaluation(self):
        for first, last in (("运行时间", "CPU时间(秒)"), ("Experiment Time", "CPU时间(秒)"), ("Experiment Time", "CPU/s")):
            with self.subTest(headers=(first, last)), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "results/solutions/nsga2.csv"
                path.parent.mkdir(parents=True)
                headers = [first, *RESULT_COLUMNS[1:-1], last]
                with path.open("w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(headers)
                    writer.writerow(["2026-11-01T12:00:01+08:00", 1, "nsga2", 19, "0.9000", "5.0000", "0.0", "NA", "1.0", "0.50"])
                before = read_table(path)[0]
                before["Experiment Time"] = format_experiment_time(before["Experiment Time"])
                before = {key: format_csv_number(value) for key, value in before.items()}
                result = self.save(root, "02")
                rows = read_table(path)
                self.assertEqual(rows[0], before)
                self.assertEqual(rows[1]["Experiment Time"], format_experiment_time(result["run_started_at"]))
                self.assertEqual(rows[1]["CPU/s"], "0.25")
                reevaluate_saved_results([Path(result["pareto_path"])], default_config(1, self.data), self.data)
                self.assertEqual(read_table(path)[0], before)
                with path.open(encoding="utf-8-sig", newline="") as file:
                    self.assertEqual(next(csv.reader(file)), headers)

    def test_merged_module_imports_without_algorithms_or_indicator_dependency(self):
        script = r'''
import importlib
import importlib.abc
import sys
blocked = {"indicators", "model", "gurobipy", "cpt_qlmopso", "nsga2", "moead", "mopso", "rlhha", "improve_rlhha"}
class BlockSearches(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.rsplit(".", 1)[-1] in blocked:
            raise AssertionError("Unexpected dependency: " + fullname)
sys.meta_path.insert(0, BlockSearches())
sys.path.insert(0, sys.argv[1])
module = importlib.import_module(sys.argv[2])
for name in ("save_run", "read_table", "write_table", "append_result", "migrate_solutions", "start_run", "finish_run"):
    assert callable(getattr(module, name))
assert not any(name.rsplit(".", 1)[-1] in blocked for name in sys.modules)
print("IO_IMPORT_OK")
'''
        for location, module in ((ROOT, "src.result_io"), (ROOT / "src", "result_io")):
            with self.subTest(module=module):
                result = subprocess.run([sys.executable, "-B", "-c", script, str(location), module], cwd=ROOT,
                                        env=dict(os.environ, PYTHONIOENCODING="utf-8"), capture_output=True,
                                        text=True, encoding="utf-8", timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("IO_IMPORT_OK", result.stdout)

    def test_merged_migration_cli_works_in_script_and_package_modes(self):
        for entry in (["src/result_io.py"], ["-m", "src.result_io"]):
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                folder = root / "results/solutions"
                folder.mkdir(parents=True)
                source = folder / "ins_01_nsga2_seed2026.csv"
                source.write_text("Z1(NSGA-II折中解),Z2(NSGA-II折中解)\n0.9000,5.0100\n", encoding="utf-8-sig")
                original = source.read_bytes()
                logs = root / "results/logs"
                logs.mkdir()
                (logs / source.with_suffix(".log").name).write_text(
                    "run_started_at=2026-11-01T12:00:01+08:00\ncpu_seconds=0.5\n", encoding="utf-8")
                command = [sys.executable, "-X", "utf8", "-B", *entry, "--directory", str(folder)]
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                outcome = json.loads(result.stdout)
                self.assertEqual(outcome["migrated"], 1)
                row = read_table(folder / "nsga2.csv")[0]
                self.assertEqual((row["Z1"], row["Z2"], row["Experiment Time"], row["CPU/s"]),
                                 ("0.9", "5.01", "2026-11-01 12:00", "0.5"))
                self.assertEqual((Path(outcome["backup"]) / source.name).read_bytes(), original)
                repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=20)
                self.assertEqual(repeated.returncode, 0, repeated.stderr)
                self.assertEqual(json.loads(repeated.stdout)["migrated"], 0)

    def test_real_cli_batch_and_repeat_create_independent_files(self):
        from src import run_experiments as runner
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "data", root / "data")
            with patch.object(runner, "PROJECT_ROOT", root), patch.object(runner, "CATALOG_PATH", root / "data/instances.csv"):
                for selection in (["--start", "1", "--end", "2"], ["--instance", "1"]):
                    argv = ["run_experiments.py", "--method", "nsga2", "--time-limit", "0.03", "--quiet", *selection]
                    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                        self.assertEqual(runner.main(), 0)
            folder = root / "results/solutions"
            from src.result_io import read_solution_index
            entries = read_solution_index(folder)
            self.assertEqual(len(entries), 3)
            self.assertFalse((folder / "summary").exists())
            self.assertFalse((folder / "nsga2.csv").exists())
            rows = [read_table(folder / entry["solution_path"])[int(entry["solution_row"]) - 1] for entry in entries]
            self.assertEqual([row["instance_id"] for row in rows], ["1", "2", "1"])
            self.assertTrue(all(row["seed"] == "2026" for row in rows))
            self.assertTrue(all(float(row["CPU/s"]) >= 0 for row in rows))
            self.assertTrue(all(datetime.fromisoformat(row["Experiment Time"]).tzinfo is None for row in rows))
            self.assertTrue(all(len(row["Experiment Time"]) == 16 for row in rows))

    def test_time_format_omits_seconds_and_timezone_and_preserves_missing_values(self):
        for value in ("2026-11-01T12:34:56.123456+08:00", "2026-11-01 12:34:56", "2026-11-01 12:34"):
            with self.subTest(value=value):
                self.assertEqual(format_experiment_time(value), "2026-11-01 12:34")
        for value in (None, "", "NA", "None"):
            self.assertEqual(format_experiment_time(value), "NA")
        with self.assertRaises(ValueError):
            format_experiment_time("invalid-date")

    def test_time_switch_handles_existing_new_and_reenabled_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save(root, "01")
            path = Path(first["solution_path"])
            self.assertEqual(read_table(path)[0]["Experiment Time"], "2026-11-01 12:00")
            before = {key: value for key, value in read_table(path)[0].items() if key != "Experiment Time"}
            with patch("src.result_io.SHOW_EXPERIMENT_TIME", False):
                self.save(root, "02")
                other = self.save(root, "03", method="moead")
                rows = read_table(path)
                self.assertEqual(rows[0], before)
                self.assertTrue(all(list(row) == RESULT_COLUMNS[1:] for row in rows))
                self.assertEqual(list(read_table(Path(other["solution_path"]))[0]), RESULT_COLUMNS[1:])
            third = self.save(root, "04")
            rows = read_table(path)
            self.assertEqual(len(rows), 3)
            self.assertEqual([row["Experiment Time"] for row in rows], ["NA", "NA", "2026-11-01 12:00"])
            self.assertEqual({key: value for key, value in rows[0].items() if key != "Experiment Time"}, before)
            self.assertEqual(third["solution_row"], 3)
            log = (root / "results/logs/01.log").read_text(encoding="utf-8")
            self.assertIn("run_started_at=2026-11-01T12:00:01+08:00", log)
            self.assertIn("solution_row=1", log)

    def test_reevaluation_with_hidden_time_updates_only_logged_row(self):
        with tempfile.TemporaryDirectory() as directory, patch("src.result_io.SHOW_EXPERIMENT_TIME", False):
            root = Path(directory)
            first = self.save(root, "01")
            self.save(root, "02")
            self.save(root, "03", instance=2)
            path = Path(first["solution_path"])
            records = read_table(path)
            for row in records:
                row["SP"], row["GD"], row["HV"] = "999", "888", "777"
            write_table(path, records)
            before = deepcopy(records)
            reevaluate_saved_results([Path(first["pareto_path"])], default_config(1, self.data), self.data,
                                     run_ids=[first["pareto_run_id"]])
            after = read_table(path)
            self.assertNotEqual(after[0]["SP"], "999")
            self.assertEqual(after[1:], before[1:])
            self.assertTrue(all("Experiment Time" not in row and len(row) == 9 for row in after))
            for key in RESULT_COLUMNS[1:]:
                if key not in {"SP", "GD", "HV"}:
                    self.assertEqual(after[0][key], before[0][key])

    def test_old_ambiguous_minute_without_logged_row_does_not_update_wrong_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save(root, "01")
            self.save(root, "02")
            path = Path(first["solution_path"])
            records = read_table(path)
            self.assertEqual(records[0]["Experiment Time"], records[1]["Experiment Time"])
            log = root / "results/logs/01.log"
            lines = [line for line in log.read_text(encoding="utf-8").splitlines() if not line.startswith("solution_row=")]
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # 旧文件没有运行索引，只能依赖日志；不能用分钟时间猜测重复实验。
            legacy = root / "results/pareto/01.csv"
            with legacy.open("w", encoding="utf-8-sig", newline="") as file:
                front = read_pareto_runs(Path(first["pareto_path"]))[0]["rows"]
                writer = csv.DictWriter(file, fieldnames=list(front[0]))
                writer.writeheader()
                writer.writerows(front)
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "无法唯一定位"):
                reevaluate_saved_results([legacy], default_config(1, self.data), self.data)
            self.assertEqual(path.read_bytes(), before)

    def test_aliases_and_schema_validation(self):
        self.assertEqual(algorithm_csv("solutions/a.csv", "improve_rlhha").name, "improve-rlhha.csv")
        self.assertEqual(algorithm_csv("solutions/a.csv", "cpt-qlmopso").name, "cpt-qlmopso.csv")
        with self.assertRaises(ValueError):
            algorithm_csv("solutions/a.csv", "../invalid")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nsga2.csv"
            path.write_text("old_header\n1\n", encoding="utf-8")
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                append_result(path, {})
            self.assertEqual(path.read_bytes(), before)

    def test_reevaluation_targets_timestamp_and_preserves_other_rows_and_times(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save(root, "01")
            second = self.save(root, "02")
            self.save(root, "03", instance=2)
            path = Path(first["solution_path"])
            rows = read_table(path)
            for row in rows:
                row["SP"], row["GD"], row["HV"] = "999", "888", "777"
            write_table(path, rows)
            before = deepcopy(rows)
            config = default_config(1, self.data)
            self.assertEqual(reevaluate_saved_results([Path(first["pareto_path"])], config, self.data,
                                                    run_ids=[first["pareto_run_id"]]), 1)
            after = read_table(path)
            self.assertNotEqual(after[0]["SP"], "999")
            self.assertEqual(after[1:], before[1:])
            for key in RESULT_COLUMNS:
                if key not in {"SP", "GD", "HV"}:
                    self.assertEqual(after[0][key], before[0][key])
            self.assertEqual(reevaluate_saved_results([Path(first["pareto_path"]), Path(second["pareto_path"])], config, self.data), 2)
            after = read_table(path)
            self.assertNotEqual(after[0]["HV"], "777")
            self.assertNotEqual(after[1]["HV"], "777")
            self.assertEqual(after[2], before[2])
            saved = path.read_bytes()
            reevaluate_saved_results([Path(second["pareto_path"])], config, self.data)
            self.assertEqual(path.read_bytes(), saved)

    def test_empty_front_is_matched_using_log_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.save(root, "01", empty=True)
            reevaluate_saved_results([Path(result["pareto_path"])], default_config(1, self.data), self.data)
            row = read_table(Path(result["solution_path"]))[0]
            self.assertEqual((row["Z1"], row["Z2"], row["SP"], row["GD"], row["HV"]), ("NA", "NA", "NA", "NA", "0"))

    def test_migration_formats_decimals_backs_up_originals_and_does_not_invent_times(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "results/solutions"
            folder.mkdir(parents=True)
            for instance in (1, 2):
                path = folder / f"ins_{instance:02d}_nsga2_seed2026.csv"
                with path.open("w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["Z1(NSGA-II折中解)", "Z2(NSGA-II折中解)", "NSGA-II CPU时间(秒)", "instance_id", "method", "seed", "SP", "GD", "HV"])
                    writer.writerow(["0.900000001", "5.0100", "99", instance, "nsga2", "2026", "0.012300", "NA", "1.0100"])
            exact = folder / "ins_01_seed19.csv"
            exact.write_text("Z1最优值,Z1'最优值,Z1'CPU时间(秒),Z2最优值,Z2CPU时间(秒)\n0.9,0.3,99,2.180054,99\n", encoding="utf-8-sig")
            original = {path.name: path.read_bytes() for path in folder.iterdir()}
            outcome = migrate_solutions(folder)
            self.assertEqual(outcome["migrated"], 3)
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ["exact.csv", "nsga2.csv"])
            rows = read_table(folder / "nsga2.csv")
            self.assertEqual(len(rows), 2)
            self.assertEqual((rows[0]["Z1"], rows[0]["Z2"], rows[0]["SP"], rows[0]["HV"]), ("0.9", "5.01", "0.0123", "1.01"))
            self.assertEqual((rows[0]["Experiment Time"], rows[0]["CPU/s"]), ("NA", "NA"))
            exact_row = read_table(folder / "exact.csv")[0]
            self.assertEqual((exact_row["Z1"], exact_row["Z2"], exact_row["seed"]), ("0.9", "2.180054", "19"))
            self.assertEqual(exact_row["Z1_PRIME"], "0.3")
            self.assertEqual(list(exact_row), EXACT_RESULT_COLUMNS)
            backup = Path(outcome["backup"])
            for name, content in original.items():
                self.assertEqual((backup / name).read_bytes(), content)
            manifest = json.loads((backup / "migration.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["sources"]), 3)
            self.assertEqual(migrate_solutions(folder)["migrated"], 0)

    def test_invalid_legacy_input_does_not_modify_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "ins_01.csv"
            source.write_text("Z1最优值,Z2最优值\n1,2\n3,4\n", encoding="utf-8-sig")
            before = hashlib.sha256(source.read_bytes()).digest()
            with self.assertRaises(ValueError):
                migrate_solutions(folder)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            self.assertFalse((folder / "exact.csv").exists())


if __name__ == "__main__":
    unittest.main()
