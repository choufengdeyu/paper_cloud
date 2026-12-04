"""验证实例与种子闭区间的组合、命令行校验及逐次保存。"""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import run_experiments as runner


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("exact", "cpt-qlmopso", "mopso", "moead", "nsga2", "naga2",
           "rlhha", "improve-rlhha", "improve_rlhha")


class SeedRangeTests(unittest.TestCase):
    def test_all_methods_accept_zero_and_maximum_seed_endpoints(self):
        for method in METHODS:
            for start, end in ((0, 2), (19, 19), (2_000_000_000, 2_000_000_000)):
                argv = ["run_experiments.py", "--method", method, "--instance", "1",
                        "--seed-start", str(start), "--seed-end", str(end)]
                with self.subTest(method=method, start=start, end=end), patch.object(sys, "argv", argv):
                    args = runner.parse_args()
                    self.assertEqual((args.seed_start, args.seed_end), (start, end))
                    self.assertIsNone(args.seed)
                    self.assertEqual(runner.selected_instances(args), [1])

    def test_invalid_or_conflicting_seed_ranges_are_rejected(self):
        cases = (
            (["--seed-start", "1"], "必须同时提供"),
            (["--seed-end", "2"], "必须同时提供"),
            (["--seed", "0", "--seed-start", "1", "--seed-end", "2"], "不能与"),
            (["--seed-start", "2", "--seed-end", "1"], "不能大于"),
            (["--seed-start", "-1", "--seed-end", "2"], "范围内的整数"),
            (["--seed-start", "0", "--seed-end", "-1"], "范围内的整数"),
            (["--seed-start", "2000000001", "--seed-end", "2000000001"], "范围内的整数"),
            (["--seed-start", "1", "--seed-end", "2000000001"], "范围内的整数"),
            (["--seed-start", "1.5", "--seed-end", "2"], "invalid int value"),
        )
        for flags, message in cases:
            stderr = io.StringIO()
            with self.subTest(flags=flags), patch.object(sys, "argv", ["run_experiments.py", "--instance", "1", *flags]), \
                    redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                runner.parse_args()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(message, stderr.getvalue())

    def test_all_methods_accept_combined_inclusive_instance_and_seed_ranges(self):
        for method in METHODS:
            for first, last, seed_start, seed_end in ((1, 3, 0, 2), (2, 2, 19, 19),
                                                       (30, 30, 2_000_000_000, 2_000_000_000)):
                argv = ["run_experiments.py", "--method", method, "--start", str(first), "--end", str(last),
                        "--seed-start", str(seed_start), "--seed-end", str(seed_end)]
                with self.subTest(method=method, first=first, last=last), patch.object(sys, "argv", argv):
                    args = runner.parse_args()
                    self.assertEqual(runner.selected_instances(args), list(range(first, last + 1)))
                    self.assertEqual((args.seed_start, args.seed_end), (seed_start, seed_end))
                    self.assertIsNone(args.instance)
                    self.assertIsNone(args.seed)

    def test_invalid_or_conflicting_instance_range_combinations_are_rejected(self):
        cases = (
            (["--instance", "1", "--start", "1", "--end", "2"], "不能与"),
            (["--start", "1"], "同时提供 --start 和 --end"),
            (["--end", "2"], "同时提供 --start 和 --end"),
            (["--start", "2", "--end", "1"], "不能大于"),
            (["--start", "1", "--end", "2", "--seed-start", "1"], "必须同时提供"),
            (["--start", "1", "--end", "2", "--seed", "3", "--seed-start", "1", "--seed-end", "2"], "不能与"),
            (["--start", "1", "--end", "2", "--seed-start", "2", "--seed-end", "1"], "不能大于"),
        )
        for flags, message in cases:
            stderr = io.StringIO()
            with self.subTest(flags=flags), patch.object(sys, "argv", ["run_experiments.py", *flags]), \
                    redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                runner.parse_args()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(message, stderr.getvalue())

    def test_real_cli_includes_both_endpoints_and_appends_a_single_seed_run(self):
        # 所有实验在临时项目副本运行，不触碰真实 results 或算法默认配置。
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
            (root / "data/instances").mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances.csv", root / "data/instances.csv")
            shutil.copy2(ROOT / "data/instances/ins_01.json", root / "data/instances/ins_01.json")
            for entry, start, end, count in ((["src/run_experiments.py"], 0, 2, 3),
                                            (["-m", "src.run_experiments"], 3, 3, 1)):
                command = [sys.executable, "-X", "utf8", "-B", *entry, "--method", "moead", "--instance", "1",
                           "--seed-start", str(start), "--seed-end", str(end), "--time-limit", "0.03", "--quiet"]
                completed = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=40)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                self.assertIn(f"共 {count} 次实验", completed.stdout)
                for seed in range(start, end + 1):
                    self.assertIn(f"seed={seed}", completed.stdout)
            folder = root / "results/solutions"
            from src.result_io import read_solution_index, read_table
            entries = read_solution_index(folder)
            self.assertEqual(len(entries), 4)
            self.assertFalse((folder / "summary").exists())
            rows = [read_table(folder / entry["solution_path"])[int(entry["solution_row"]) - 1] for entry in entries]
            self.assertEqual([row["seed"] for row in rows], ["0", "1", "2", "3"])
            self.assertTrue(all(row["instance_id"] == "1" and row["method"] == "moead" for row in rows))
            for seed in range(4):
                run_name = f"ins_01_moead_seed{seed}"
                log = (root / f"results/logs/{run_name}.log").read_text(encoding="utf-8")
                self.assertIn(f"\nseed={seed}\n", log)
                self.assertIn("\ndata_seed=1\n", log)
                from src.result_io import read_pareto_runs
                paths = list((root / "results/pareto/ins_01/moead").glob(f"seed{seed}_gen*_*.csv"))
                self.assertEqual(len(paths), 1)
                front = read_pareto_runs(paths[0])[0]["rows"]
                self.assertTrue(front)
                self.assertTrue(all(row["seed"] == str(seed) for row in front))

    def test_real_cli_combines_ranges_and_saves_every_instance_seed_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
            (root / "data/instances").mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances.csv", root / "data/instances.csv")
            for instance in (1, 2):
                name = f"ins_{instance:02d}.json"
                shutil.copy2(ROOT / "data/instances" / name, root / "data/instances" / name)
            command = [sys.executable, "-X", "utf8", "-B", "src/run_experiments.py", "--method", "moead",
                       "--start", "1", "--end", "2", "--seed-start", "3", "--seed-end", "4",
                       "--time-limit", "0.03", "--quiet"]
            completed = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=40)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("2 个实例", completed.stdout)
            self.assertIn("共 4 次实验", completed.stdout)
            from src.result_io import read_pareto_runs, read_solution_index, read_table
            folder = root / "results/solutions"
            entries = read_solution_index(folder)
            self.assertEqual(len(entries), 4)
            rows = [read_table(folder / entry["solution_path"])[int(entry["solution_row"]) - 1] for entry in entries]
            self.assertEqual([(int(row["instance_id"]), int(row["seed"])) for row in rows],
                             [(1, 3), (1, 4), (2, 3), (2, 4)])
            for entry in entries:
                instance, seed = int(entry["instance_id"]), int(entry["seed"])
                self.assertEqual(entry["solution_path"], f"ins_{instance:02d}/moead.csv")
                run = read_pareto_runs(root / "results/pareto" / entry["pareto_path"])[0]
                self.assertEqual((int(run["metadata"]["instance_id"]), int(run["metadata"]["seed"])),
                                 (instance, seed))
                self.assertTrue(all(int(row["instance_id"]) == instance and int(row["seed"]) == seed
                                    for row in run["rows"]))
                log = (root / f"results/logs/ins_{instance:02d}_moead_seed{seed}.log").read_text(encoding="utf-8")
                self.assertIn(f"\nseed={seed}\n", log)

    def test_combined_ranges_use_instance_first_order_and_continue_after_failure(self):
        calls = []

        def solver(*, instance_id, seed=2026, data, **kwargs):
            calls.append((instance_id, seed, data))
            if (instance_id, seed) == (1, 2):
                raise RuntimeError("simulated failure")
            return {"seed": seed, "status": "TEST_COMPLETED", "objectives": {},
                    "metrics": {"SP": None, "GD": None, "HV": None, "pareto_size": None,
                                "metric_status": "TEST"}, "solution_path": kwargs["solution_path"]}

        for method in METHODS:
            calls.clear()
            stdout, stderr = io.StringIO(), io.StringIO()
            argv = ["run_experiments.py", "--method", method, "--start", "1", "--end", "2",
                    "--seed-start", "1", "--seed-end", "3"]
            with self.subTest(method=method), patch.object(sys, "argv", argv), \
                    patch.object(runner, "load_solver", return_value=solver), \
                    patch.object(runner, "load_or_create_config", return_value={"calibrated": True}), \
                    patch.object(runner, "data_loader", side_effect=lambda path: object()), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(runner.main(), 1)
            self.assertEqual([(instance, seed) for instance, seed, data in calls],
                             [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)])
            self.assertEqual(len({id(data) for instance, seed, data in calls}), 6)
            self.assertIn("共 6 次实验", stdout.getvalue())
            self.assertEqual(stderr.getvalue().count("失败"), 1)
            self.assertIn("实例 1，seed=2 失败", stderr.getvalue())

    def test_one_failed_seed_does_not_skip_remaining_seeds_for_any_method(self):
        called_seeds = []

        def solver(*, seed=2026, **kwargs):
            called_seeds.append(seed)
            if seed == 2:
                raise RuntimeError("simulated failure")
            return {"seed": seed, "status": "TEST_COMPLETED", "objectives": {},
                    "metrics": {"SP": None, "GD": None, "HV": None, "pareto_size": None,
                                "metric_status": "TEST"}, "solution_path": kwargs["solution_path"]}

        for method in METHODS:
            called_seeds.clear()
            stderr = io.StringIO()
            argv = ["run_experiments.py", "--method", method, "--instance", "1", "--seed-start", "1", "--seed-end", "3"]
            with self.subTest(method=method), patch.object(sys, "argv", argv), \
                    patch.object(runner, "load_solver", return_value=solver), \
                    patch.object(runner, "load_or_create_config", return_value={"calibrated": True}), \
                    patch.object(runner, "data_loader", return_value=object()), \
                    redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                self.assertEqual(runner.main(), 1)
            self.assertEqual(called_seeds, [1, 2, 3])
            self.assertEqual(stderr.getvalue().count("失败"), 1)
            self.assertIn("seed=2 失败", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
