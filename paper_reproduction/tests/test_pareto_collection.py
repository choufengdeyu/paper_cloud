"""独立前沿文件、秒级命名、重复运行隔离、指标重评和无损迁移测试。"""

import csv
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

from src.indicators import calibrate_hv_config, default_config, evaluate_front, reevaluate_saved_results, refresh_project_hv
from src.model import data_loader
from src.result_io import (
    PARETO_COLUMNS, append_pareto_run, format_csv_number, migrate_pareto, pareto_metadata_path, pareto_run_path,
    read_pareto_runs, read_table, save_run,
)


ROOT = Path(__file__).resolve().parents[1]
from tests.legacy_solution_fixture import save_individual_run as save_run


class ParetoCollectionTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def save(self, root, values, *, seed=19, method="nsga2", log_name="same", empty=False):
        front = [] if empty else [SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True}) for z1, z2 in values]
        result = {"instance_id": 1, "optimization_method": method, "seed": seed,
                  "generations": 100,
                  "run_started_at": "2026-11-04T14:05:12.123456+08:00", "cpu_seconds": 0.25,
                  "status": "HEURISTIC_COMPLETED", "pareto_front": front,
                  "objectives": {"z1_original_value": front[0].z1 if front else None,
                                 "z2_operating_cost": front[0].z2 if front else None}}
        return save_run(result, self.data, root / f"results/logs/{log_name}.log", root / "results/solutions/unused.csv")

    def test_repeated_seed_and_identical_second_create_distinct_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save(root, [(0.9, 5), (0.7, 3)])
            second = self.save(root, [(0.95, 9), (0.8, 7), (0.6, 2)])
            third = self.save(root, [(0.85, 4)], seed=20, log_name="other")
            path = Path(first["pareto_path"])
            self.assertEqual(path, root / "results/pareto/ins_01/nsga2/seed19_gen100_20261104-140512.csv")
            self.assertEqual(Path(second["pareto_path"]).name, "seed19_gen100_20261104-140512_02.csv")
            self.assertNotEqual(first["pareto_path"], second["pareto_path"])
            self.assertNotEqual(first["pareto_run_id"], second["pareto_run_id"])
            paths = [Path(result["pareto_path"]) for result in (first, second, third)]
            runs = [read_pareto_runs(item)[0] for item in paths]
            self.assertEqual([len(run["rows"]) for run in runs], [2, 3, 1])
            self.assertEqual([run["row_start"] for run in runs], [1, 1, 1])
            self.assertEqual([str(run["metadata"]["solution_row"]) for run in runs], ["1", "1", "1"])
            self.assertFalse(runs[0]["update_log"])
            self.assertTrue(runs[1]["update_log"])
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, PARETO_COLUMNS)
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual(second["selected_pareto_row"], 1)
            self.assertEqual(third["selected_pareto_row"], 1)
            self.assertTrue(all(row["Experiment Time"] == "2026-11-04 14:05" for row in rows))
            with (root / "results/pareto/index.csv").open(encoding="utf-8-sig", newline="") as file:
                entries = list(csv.DictReader(file))
            self.assertEqual(len(entries), 3)
            self.assertEqual({entry["run_id"] for entry in entries}, {result["pareto_run_id"] for result in (first, second, third)})
            self.assertTrue(all((root / "results/pareto" / entry["pareto_path"]).exists() for entry in entries))
            with self.assertRaises(FileExistsError):
                append_pareto_run(path, runs[0]["rows"], runs[0]["metadata"], root / "results/logs/same.log")

    def test_reevaluation_computes_each_run_front_not_the_union(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save(root, [(0.9, 5), (0.7, 3)])
            second = self.save(root, [(0.95, 9), (0.8, 7), (0.6, 2)])
            paths = [Path(result["pareto_path"]) for result in (first, second)]
            config = calibrate_hv_config(1, self.data, paths)
            before = [path.read_bytes() for path in paths]
            expected = []
            for run in (read_pareto_runs(path)[0] for path in paths):
                values = [SimpleNamespace(z1=float(row["Z1"]), z2=float(row["Z2"]), plan={"feasible": True}) for row in run["rows"]]
                expected.append(evaluate_front(values, config)[0])
            self.assertNotEqual(expected[0]["HV"], expected[1]["HV"])
            self.assertEqual(reevaluate_saved_results(paths, config, self.data), 2)
            rows = [read_table(Path(result["solution_path"]))[0] for result in (first, second)]
            for row, metrics in zip(rows, expected):
                self.assertEqual(row["HV"], str(format_csv_number(metrics["HV"])))
                self.assertEqual(row["SP"], str(format_csv_number(metrics["SP"])))
            self.assertEqual([path.read_bytes() for path in paths], before)
            before = Path(first["solution_path"]).read_bytes()
            self.assertEqual(reevaluate_saved_results(paths, config, self.data, dry_run=True,
                                                    run_ids=[first["pareto_run_id"]]), 1)
            self.assertEqual(Path(first["solution_path"]).read_bytes(), before)

    def test_index_covers_empty_runs_and_rejects_missing_or_inconsistent_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.save(root, [(0.9, 5)])
            second = self.save(root, [], empty=True)
            paths = [Path(result["pareto_path"]) for result in (first, second)]
            self.assertEqual([read_pareto_runs(path)[0]["row_count"] for path in paths], [1, 0])
            self.assertEqual(reevaluate_saved_results(paths, default_config(1, self.data), self.data), 2)
            self.assertEqual(read_table(Path(second["solution_path"]))[0]["HV"], "0")
            path = paths[1]
            index_path = pareto_metadata_path(path)
            saved = index_path.read_bytes()
            index = json.loads(saved)
            index["runs"][0]["row_start"] = 999
            index_path.write_text(json.dumps(index), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "行范围不一致"):
                read_pareto_runs(path)
            index_path.unlink()
            with self.assertRaisesRegex(ValueError, "缺少运行行范围索引"):
                read_pareto_runs(path)

    def test_migration_backs_up_and_preserves_every_source_point(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = [self.save(root, [(0.9, 5), (0.7, 3)], seed=19, log_name="ins_01_nsga2_seed19"),
                       self.save(root, [(0.95, 8), (0.8, 4)], seed=20, log_name="ins_01_nsga2_seed20")]
            combined = root / "results/pareto/ins_01/nsga2.csv"
            originals = {}
            for result in results:
                path = Path(result["pareto_path"])
                run = read_pareto_runs(path)[0]
                metadata = dict(run["metadata"])
                metadata["selected_pareto_row"] = 1 if result is results[0] else 3
                saved = append_pareto_run(combined, run["rows"], metadata, run["log"], run_id=run["run_id"])
                with run["log"].open("a", encoding="utf-8") as file:
                    file.write(f"\npareto_row_start={saved['row_start']}\nselected_pareto_row={metadata['selected_pareto_row']}\n")
                path.unlink()
                pareto_metadata_path(path).unlink()
            originals[combined.name] = combined.read_bytes()
            (root / "results/pareto/index.csv").unlink()
            summaries = [Path(result["solution_path"]) for result in results]
            previous = [path.read_bytes() for path in summaries]
            report = migrate_pareto(root / "results/pareto")
            self.assertEqual(report["migrated"], 2)
            self.assertEqual([path.read_bytes() for path in summaries], previous)
            files = list((root / "results/pareto/ins_01/nsga2").glob("*.csv"))
            self.assertEqual(len(files), 2)
            self.assertEqual(sum(read_pareto_runs(path)[0]["row_count"] for path in files), 4)
            self.assertEqual({read_pareto_runs(path)[0]["run_id"] for path in files},
                             {result["pareto_run_id"] for result in results})
            self.assertTrue(all(int(read_pareto_runs(path)[0]["metadata"]["selected_pareto_row"]) == 1 for path in files))
            self.assertFalse(combined.exists())
            for name, raw in originals.items():
                self.assertEqual((Path(report["backup"]) / "pareto/ins_01" / name).read_bytes(), raw)
            saved = [path.read_bytes() for path in files]
            self.assertEqual(migrate_pareto(root / "results/pareto")["migrated"], 0)
            self.assertEqual([path.read_bytes() for path in files], saved)

    def test_unknown_history_is_not_inferred_from_current_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = {"instance_id": 1, "method": "mopso", "seed": 5}
            path = pareto_run_path(Path(directory) / "pareto", metadata)
            self.assertEqual(path.name, "seed5_genNA_NA.csv")
            metadata.update(iterations=0, run_started_at="2026-11-04T14:30:55+08:00")
            self.assertEqual(pareto_run_path(Path(directory) / "pareto", metadata).name,
                             "seed5_gen0_20261104-143055.csv")

    def test_hv_refresh_scans_instance_folders_and_reevaluates_all_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/instances").mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances/ins_01.json", root / "data/instances/ins_01.json")
            first = self.save(root, [(0.9, 5), (0.7, 3)])
            self.save(root, [(0.95, 9), (0.8, 7), (0.6, 2)])
            self.save(root, [(0.85, 4)], method="moead", seed=20)
            report = refresh_project_hv(root)
            self.assertEqual(report["updated_fronts"], 3)
            self.assertEqual(report["instances"][0]["fronts"], 3)
            self.assertEqual(report["instances"][0]["hv"]["lower"], [0, 2])
            self.assertEqual(report["instances"][0]["hv"]["upper"], [1, 9])
            self.assertTrue(all(row["HV"] != "NA" for row in read_table(Path(first["solution_path"]))))


if __name__ == "__main__":
    unittest.main()
