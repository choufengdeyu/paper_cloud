"""单次结果目录、唯一运行关联、无汇总迁移和指标重评回归测试。"""

import csv
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

from src.indicators import calibrate_hv_config, default_config, reevaluate_saved_results, refresh_project_hv
from src.model import data_loader
from src.result_io import (
    EXACT_RESULT_COLUMNS, RESULT_COLUMNS, append_result, indexed_solution, pareto_metadata_path,
    read_solution_index, read_table, reorganize_solutions, save_run, solution_files, solution_metadata_path,
)
from tests.legacy_solution_fixture import save_legacy_run


ROOT = Path(__file__).resolve().parents[1]
from tests.legacy_solution_fixture import save_individual_run as save_run


class SolutionArchiveTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def save(self, root, *, seed=5, points=((0.9, 5), (0.7, 3)), legacy=False):
        front = [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in points]
        result = {"instance_id": 1, "optimization_method": "nsga2", "seed": seed, "generations": 100,
                  "run_started_at": "2026-11-04T14:30:55.123456+08:00", "cpu_seconds": 0.25,
                  "status": "HEURISTIC_COMPLETED", "pareto_front": front,
                  "objectives": {"z1_original_value": front[0].z1 if front else None,
                                 "z2_operating_cost": front[0].z2 if front else None}}
        save = save_legacy_run if legacy else save_run
        return save(result, self.data, root / f"results/logs/seed{seed}.log", root / "results/solutions/unused.csv")

    def test_repeated_runs_have_independent_results_and_matching_front_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = self.save(root), self.save(root)
            folder = root / "results/solutions"
            self.assertEqual(Path(first["solution_path"]).name, "seed5_gen100_20261104-143055.csv")
            self.assertEqual(Path(second["solution_path"]).name, "seed5_gen100_20261104-143055_02.csv")
            self.assertEqual(len(solution_files(folder)), 2)
            self.assertEqual(len(read_solution_index(folder)), 2)
            self.assertFalse((folder / "summary").exists())
            self.assertFalse((folder / "nsga2.csv").exists())
            for result in (first, second):
                path = Path(result["solution_path"])
                self.assertEqual(path.parent, folder / "ins_01/nsga2")
                self.assertEqual(path.name, Path(result["pareto_path"]).name)
                self.assertEqual(result["run_id"], result["pareto_run_id"])
                self.assertEqual(indexed_solution(folder, result["run_id"]), path)
                rows = read_table(path)
                self.assertEqual(len(rows), 1)
                self.assertEqual(list(rows[0]), RESULT_COLUMNS)
                self.assertEqual(rows[0]["Experiment Time"], "2026-11-04 14:30")
                self.assertEqual(result["solution_row"], 1)

    def test_exact_has_prime_column_and_no_generation_or_pareto(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stages = {name: {"status": "OPTIMAL", "objective_value": value}
                      for name, value in (("z1_original", 0.9), ("z1_prime", 0.3), ("z2", 2.0))}
            result = {"instance_id": 1, "seed": 2026, "status": "OPTIMAL", "stages": stages,
                      "run_started_at": "2026-11-04T15:00:12+08:00"}
            save_run(result, self.data, root / "results/logs/exact.log", root / "results/solutions/exact.csv")
            path = Path(result["solution_path"])
            self.assertEqual(path.name, "seed2026_20261104-150012.csv")
            row = read_table(path)[0]
            self.assertEqual(list(row), EXACT_RESULT_COLUMNS)
            self.assertEqual(row["Z1_PRIME"], "0.3")
            self.assertEqual((row["SP"], row["GD"], row["HV"]), ("NA", "NA", "NA"))
            self.assertFalse((root / "results/pareto").exists())
            self.assertEqual(read_solution_index(root / "results/solutions")[0]["pareto_path"], "NA")

    def test_reevaluation_uses_run_id_not_stale_summary_row(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.save(root)
            second = self.save(root, points=((0.95, 9), (0.8, 7), (0.6, 2)))
            paths = [Path(result["pareto_path"]) for result in (first, second)]
            config = calibrate_hv_config(1, self.data, paths)
            untouched = Path(second["solution_path"]).read_bytes()
            meta_path = pareto_metadata_path(paths[0])
            item = json.loads(meta_path.read_text(encoding="utf-8"))
            item["runs"][0]["metadata"]["solution_row"] = 999
            meta_path.write_text(json.dumps(item), encoding="utf-8")
            self.assertEqual(reevaluate_saved_results([paths[0]], config, self.data), 1)
            self.assertNotEqual(read_table(Path(first["solution_path"]))[0]["HV"], "NA")
            self.assertEqual(Path(second["solution_path"]).read_bytes(), untouched)
            data = json.loads(solution_metadata_path(Path(first["solution_path"])).read_text(encoding="utf-8"))
            self.assertEqual(data["run_id"], first["run_id"])
            self.assertGreater(data["metadata"]["HV"], 0)

    def test_migration_preserves_matched_and_unmatched_rows_without_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.save(root, legacy=True)
            self.save(root, seed=6, legacy=True)
            table = root / "results/solutions/nsga2.csv"
            unknown = {**read_table(table)[0], "seed": "42", "Experiment Time": "NA", "Z1": "0.50000", "Z2": "123.4500"}
            append_result(table, unknown)
            before = table.read_bytes()
            previous_rows = read_table(table)
            front_before = Path(first["pareto_path"]).read_bytes()
            report = reorganize_solutions(table.parent)
            self.assertEqual(report["migrated"], 3)
            self.assertEqual(report["matched_pareto"], 2)
            self.assertEqual(report["unmatched_history"], 1)
            self.assertFalse(table.exists())
            self.assertFalse((table.parent / "summary").exists())
            entries = read_solution_index(table.parent)
            self.assertEqual(len(entries), 3)
            for entry, old in zip(entries, previous_rows):
                path = table.parent / entry["solution_path"]
                self.assertEqual(read_table(path), [old])
            self.assertEqual(Path(first["pareto_path"]).read_bytes(), front_before)
            self.assertEqual((Path(report["backup"]) / "solutions/nsga2.csv").read_bytes(), before)
            unknown_path = table.parent / entries[-1]["solution_path"]
            self.assertEqual(unknown_path.name, "seed42_genNA_NA.csv")
            self.assertEqual(reorganize_solutions(table.parent)["migrated"], 0)

    def test_wrong_index_identity_is_rejected_without_updating_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = self.save(root), self.save(root, seed=6)
            directory = root / "results/solutions"
            entries = read_solution_index(directory)
            entries[0]["solution_path"] = entries[1]["solution_path"]
            with (directory / "index.csv").open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(entries[0]))
                writer.writeheader()
                writer.writerows(entries)
            before = [Path(result["solution_path"]).read_bytes() for result in (first, second)]
            with self.assertRaisesRegex(ValueError, "编号与索引不一致"):
                reevaluate_saved_results([Path(first["pareto_path"])], default_config(1, self.data), self.data)
            self.assertEqual([Path(result["solution_path"]).read_bytes() for result in (first, second)], before)

    def test_hv_refresh_finds_individual_results_and_preserves_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data/instances").mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances/ins_01.json", root / "data/instances/ins_01.json")
            first = self.save(root)
            self.save(root, seed=6, points=((0.95, 9), (0.8, 7), (0.6, 2)))
            index = root / "results/solutions/index.csv"
            before = index.read_bytes()
            report = refresh_project_hv(root)
            self.assertEqual(report["updated_fronts"], 2)
            self.assertEqual(index.read_bytes(), before)
            self.assertNotEqual(read_table(Path(first["solution_path"]))[0]["HV"], "NA")


if __name__ == "__main__":
    unittest.main()
