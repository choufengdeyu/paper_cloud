"""按实例/算法合并结果、gen 列、运行行号与指标重评保护测试。"""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.indicators import _write_csv, calibrate_hv_config, reevaluate_saved_results
from src.model import data_loader
from src.result_io import (
    consolidate_solutions, grouped_result_headers, read_solution_index, read_table,
    save_run, solution_files, solution_metadata_path, solution_record_location,
)


ROOT = Path(__file__).resolve().parents[1]


class GroupedSolutionTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def save(self, root, *, instance=1, method="nsga2", seed=5, gen=100,
             points=((0.9, 5), (0.7, 3)), individual=False):
        front = [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in points]
        result = {"instance_id": instance, "optimization_method": method, "seed": seed,
                  "run_started_at": "2026-11-04T14:30:55.123456+08:00", "cpu_seconds": 0.25,
                  "status": "HEURISTIC_COMPLETED", "pareto_front": front,
                  "objectives": {"z1_original_value": front[0].z1, "z2_operating_cost": front[0].z2}}
        if gen is not None:
            result["generations"] = gen
        return save_run(result, self.data, root / f"results/logs/{instance}_{method}_{seed}.log",
                        root / "results/solutions/unused.csv", _individual_solution=individual)

    def test_same_instance_method_append_rows_with_exact_requested_header(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = self.save(root), self.save(root, seed=6, gen=7)
            path = Path(first["solution_path"])
            self.assertEqual(path, root / "results/solutions/ins_01/nsga2.csv")
            self.assertEqual(first["solution_path"], second["solution_path"])
            self.assertEqual([row["gen"] for row in read_table(path)], ["100", "7"])
            self.assertTrue(all(row["GD"] == "NA" and row["HV"] == "NA" for row in read_table(path)))
            with path.open(encoding="utf-8-sig", newline="") as file:
                self.assertEqual(next(csv.reader(file)), [
                    "Experiment Time", "instance_id", "method", "seed", "gen",
                    "Z1", "Z2", "SP", "GD", "HV", "CPU时间(秒)"])
            self.assertEqual([first["solution_row"], second["solution_row"]], [1, 2])
            entries = read_solution_index(root / "results/solutions")
            self.assertEqual([row["solution_row"] for row in entries], ["1", "2"])
            self.assertFalse((path.parent / "nsga2").exists())
            self.assertFalse((root / "results/solutions/summary").exists())

    def test_different_instances_and_methods_use_distinct_algorithm_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.save(root)
            self.save(root, instance=2)
            self.save(root, method="mopso")
            files = solution_files(root / "results/solutions")
            self.assertEqual({str(path.relative_to(root / "results/solutions")) for path in files},
                             {str(Path("ins_01/nsga2.csv")), str(Path("ins_02/nsga2.csv")),
                              str(Path("ins_01/mopso.csv"))})

    def test_zero_and_unknown_iterations_are_not_replaced_by_defaults(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            zero = self.save(root, gen=0)
            unknown = self.save(root, seed=42, gen=None)
            self.assertEqual([row["gen"] for row in read_table(Path(zero["solution_path"]))], ["0", "NA"])
            location = solution_record_location(root / "results/solutions", unknown["run_id"])
            self.assertEqual(location[1], 1)

    def test_exact_keeps_prime_after_z1_and_gen_is_na(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = {"instance_id": 1, "seed": 2026, "status": "OPTIMAL", "run_started_at": "2026-11-04 15:00:12",
                      "stages": {name: {"status": "OPTIMAL", "objective_value": value}
                                 for name, value in (("z1_original", 0.9), ("z1_prime", 0.3), ("z2", 2.0))}}
            save_run(result, self.data, root / "results/logs/exact.log", root / "results/solutions/exact.csv")
            path = Path(result["solution_path"])
            self.assertEqual(path.name, "exact.csv")
            row = read_table(path)[0]
            self.assertEqual(row["gen"], "NA")
            self.assertEqual(row["Z1_PRIME"], "0.3")
            with path.open(encoding="utf-8-sig", newline="") as file:
                headers = next(csv.reader(file))
            self.assertEqual(headers, grouped_result_headers("exact"))
            self.assertEqual(headers[headers.index("Z1") + 1], "Z1_PRIME")

    def test_reevaluation_updates_only_selected_run_row(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.save(root)
            second = self.save(root, gen=7, points=((0.95, 9), (0.8, 7), (0.6, 2)))
            fronts = [Path(result["pareto_path"]) for result in (first, second)]
            config = calibrate_hv_config(1, self.data, fronts)
            path = Path(first["solution_path"])
            before = read_table(path)
            self.assertEqual(reevaluate_saved_results([fronts[0]], config, self.data), 1)
            after = read_table(path)
            self.assertNotEqual(after[0]["HV"], "NA")
            self.assertEqual(after[1], before[1])
            self.assertEqual(after[0]["gen"], "100")
            self.assertEqual(reevaluate_saved_results(fronts, config, self.data), 2)
            self.assertNotEqual(read_table(path)[1]["HV"], "NA")

    def test_modified_original_row_is_not_silently_reassigned(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.save(root)
            self.save(root, points=((0.95, 9), (0.8, 7), (0.6, 2)))
            path = Path(first["solution_path"])
            rows = read_table(path)
            rows[0]["Z1"] = "0.123"
            _write_csv(path, list(rows[0]), rows)
            with self.assertRaisesRegex(ValueError, "原始数据行已改变"):
                solution_record_location(root / "results/solutions", first["run_id"])

    def test_migration_preserves_every_old_value_and_indexed_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = [self.save(root, individual=True), self.save(root, seed=6, gen=7, individual=True),
                       self.save(root, seed=42, gen=None, individual=True)]
            old = [read_table(Path(result["solution_path"]))[0] for result in results]
            front_bytes = [Path(result["pareto_path"]).read_bytes() for result in results]
            directory = root / "results/solutions"
            report = consolidate_solutions(directory)
            self.assertEqual(report["migrated"], 3)
            self.assertEqual(report["algorithm_tables"], 1)
            path = directory / "ins_01/nsga2.csv"
            rows = read_table(path)
            for original, actual in zip(old, rows):
                self.assertEqual({key: value for key, value in actual.items() if key != "gen"}, original)
            self.assertEqual([row["gen"] for row in rows], ["100", "7", "NA"])
            self.assertEqual([Path(result["pareto_path"]).read_bytes() for result in results], front_bytes)
            for index, result in enumerate(results):
                located = solution_record_location(directory, result["run_id"])
                self.assertEqual(located[:2], (path, index))
                self.assertTrue(solution_metadata_path(path, result["run_id"]).exists())
                self.assertFalse(Path(result["solution_path"]).exists())
            self.assertFalse((directory / "ins_01/nsga2").exists())
            self.assertEqual(consolidate_solutions(directory)["migrated"], 0)

    def test_time_switch_does_not_break_run_id_matching(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.save(root)
            with patch("src.result_io.SHOW_EXPERIMENT_TIME", False):
                self.save(root, seed=6)
            self.save(root, seed=7)
            location = solution_record_location(root / "results/solutions", first["run_id"])
            self.assertEqual(location[1], 0)
            self.assertEqual(read_table(location[0])[0]["Experiment Time"], "2026-11-04 14:30")


if __name__ == "__main__":
    unittest.main()
