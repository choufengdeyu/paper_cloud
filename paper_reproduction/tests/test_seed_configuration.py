"""验证算法定义、命令行、实际随机数生成器及保存结果采用同一个种子。"""

import ast
import csv
import importlib
import inspect
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.model import data_loader
from src.result_io import DEFAULT_SEED, get_default_seed, resolve_seed


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("cpt-qlmopso", "cpt_qlmopso", "CPTQLMOPSO", {"particles": 8, "iterations": 3}),
    ("mopso", "mopso", "MOPSO", {"particles": 8, "iterations": 3}),
    ("nsga2", "nsga2", "NSGA2", {"population_size": 8, "generations": 3}),
    ("moead", "moead", "MOEAD", {"population_size": 8, "generations": 3}),
    ("rlhha", "rlhha", "RLHHA", {"population_size": 8, "generations": 3}),
)


def change_definition_seed(path, class_name, value):
    """只修改临时源码副本的参数默认值，不改真实项目中的算法配置。"""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    if class_name is None:
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "solve_instance")
    else:
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    arguments = function.args.posonlyargs + function.args.args
    index = next(i for i, arg in enumerate(arguments) if arg.arg == "seed")
    function.args.defaults[index - (len(arguments) - len(function.args.defaults))] = ast.Constant(value=value)
    path.write_text(ast.unparse(ast.fix_missing_locations(tree)) + "\n", encoding="utf-8")


class SeedConfigurationTests(unittest.TestCase):
    def test_default_reader_priority_zero_and_validation(self):
        class Configured:
            def __init__(self, seed=71):
                pass
        def unset(seed=None):
            pass
        def required(seed):
            pass
        def missing():
            pass
        self.assertEqual(get_default_seed(Configured), 71)
        for definition in (unset, required, missing):
            self.assertEqual(get_default_seed(definition), DEFAULT_SEED)
        self.assertEqual(resolve_seed("test", 1, None, default_seed=71), 71)
        self.assertEqual(resolve_seed("test", 30, None, default_seed=71), 71)
        for explicit in (0, 19, 2026):
            self.assertEqual(resolve_seed("test", 1, explicit, default_seed=71), explicit)
        self.assertEqual(resolve_seed("test", 1, None, default_seed=0), 0)
        for invalid in (-1, 2_000_000_001, True, 1.5):
            with self.subTest(default=invalid), self.assertRaises(ValueError):
                resolve_seed("test", 1, None, default_seed=invalid)
            self.assertEqual(resolve_seed("test", 1, 19, default_seed=invalid), 19)

    def test_solver_function_defaults_follow_algorithm_definitions(self):
        for method, name, class_name, _ in CASES:
            with self.subTest(method=method):
                module = importlib.import_module("src." + name)
                default = inspect.signature(getattr(module, class_name)).parameters["seed"].default
                self.assertEqual(get_default_seed(module.solve_instance), default)

    def test_python_wrapper_rng_csv_and_log_use_the_same_seed(self):
        data = data_loader(ROOT / "data/instances/ins_01.json")
        omitted = object()
        original_random = random.Random
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method, name, class_name, options in CASES:
                module = importlib.import_module("src." + name)
                cls = getattr(module, class_name)
                default = get_default_seed(cls)
                outcome = cls(data, seed=19, **options).solve()
                for index, explicit in enumerate((omitted, None, 0, 41)):
                    expected = default if explicit is omitted or explicit is None else explicit
                    kwargs = {} if explicit is omitted else {"seed": explicit}
                    log = root / f"results/logs/{name}_{index}.log"
                    with self.subTest(method=method, seed=expected), patch.object(cls, "solve", return_value=outcome), \
                            patch.object(module.random, "Random", wraps=original_random) as rng:
                        result = module.solve_instance(1, data, log, root / f"results/solutions/{name}.csv",
                                                       show_console=False, **kwargs)
                        rng.assert_called_once_with(expected)
                    self.assertEqual(result["seed"], expected)
                    with Path(result["solution_path"]).open(encoding="utf-8-sig", newline="") as file:
                        rows = list(csv.DictReader(file))
                    self.assertEqual(rows[-1]["seed"], str(expected))
                    self.assertIn(f"\nseed={expected}\n", log.read_text(encoding="utf-8"))
                    with Path(result["pareto_path"]).open(encoding="utf-8-sig", newline="") as file:
                        front_rows = list(csv.DictReader(file))
                    first = result["pareto_row_start"] - 1
                    current = front_rows[first:first + result["pareto_row_count"]]
                    self.assertTrue(current)
                    self.assertTrue(all(row["seed"] == str(expected) for row in current))

    def test_real_cli_reads_edited_definitions_and_explicit_zero_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
            (root / "data/instances").mkdir(parents=True)
            shutil.copy2(ROOT / "data/instances.csv", root / "data/instances.csv")
            shutil.copy2(ROOT / "data/instances/ins_01.json", root / "data/instances/ins_01.json")
            cases = []
            for index, (method, name, class_name, _) in enumerate(CASES):
                default = 301 + index
                change_definition_seed(root / f"src/{name}.py", class_name, default)
                cases.append((method, name, default))
            change_definition_seed(root / "src/exact_solver.py", None, 901)
            cases.append(("exact", "exact_solver", 901))
            for method, name, default in cases:
                for explicit in (None, 0):
                    expected = default if explicit is None else explicit
                    entry = ["src/run_experiments.py"] if explicit is None else ["-m", "src.run_experiments"]
                    command = [sys.executable, "-X", "utf8", "-B", *entry, "--method", method,
                               "--instance", "1", "--time-limit", "0.03", "--quiet"]
                    if explicit is not None:
                        command.extend(["--seed", str(explicit)])
                    with self.subTest(method=method, explicit=explicit):
                        completed = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                                   encoding="utf-8", timeout=40)
                        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                        self.assertIn(f"seed={expected}", completed.stdout)
                        self.assertNotIn("seed=None", completed.stdout)
                        from src.result_io import read_solution_index
                        entry = next(entry for entry in reversed(read_solution_index(root / "results/solutions"))
                                     if entry["method"] == method and entry["seed"] == str(expected))
                        with (root / "results/solutions" / entry["solution_path"]).open(encoding="utf-8-sig", newline="") as file:
                            records = list(csv.DictReader(file))
                        self.assertEqual(records[-1]["seed"], str(expected))
                        suffix = "" if method == "exact" else "_" + name
                        run = f"ins_01{suffix}_seed{expected}"
                        log = root / f"results/logs/{run}.log"
                        content = log.read_text(encoding="utf-8")
                        self.assertIn(f"\nseed={expected}\n", content)
                        self.assertIn("\ndata_seed=1\n", content)
                        if method != "exact":
                            from src.result_io import read_pareto_runs
                            paths = list((root / f"results/pareto/ins_01/{method}").glob(f"seed{expected}_gen*_*.csv"))
                            self.assertEqual(len(paths), 1)
                            front = read_pareto_runs(paths[0])[0]["rows"]
                            self.assertTrue(front)
                            self.assertTrue(all(row["seed"] == str(expected) for row in front))
                        elif expected != 0:
                            stages = json.loads(next(line.partition("=")[2] for line in content.splitlines()
                                                     if line.startswith("exact_stages=")))
                            for stage in stages.values():
                                self.assertRegex(Path(stage["log_file"]).read_text(encoding="utf-8"), r"Seed\s+901")


if __name__ == "__main__":
    unittest.main()
