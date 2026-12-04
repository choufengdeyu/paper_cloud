"""验证各算法独立运行、共同评价逻辑不变且不串用其他算法的状态。"""

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from src.cpt_qlmopso import CPTQLMOPSO
from src.model import data_loader
from src.mopso import MOPSO
from src.nsga2 import NSGA2
from src.rlhha import RLHHA
from src.schedule_evaluator import ScheduleEvaluator


ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = (
    ("cpt", CPTQLMOPSO, {"particles": 8, "iterations": 3}),
    ("rlhha", RLHHA, {"population_size": 8, "generations": 3}),
    ("mopso", MOPSO, {"particles": 8, "iterations": 3}),
    ("nsga2", NSGA2, {"population_size": 8, "generations": 3}),
)

# 完整档案指纹包含位置、原始双目标和调度明细；基线经论文公式及 Gurobi 交叉验证后更新。
BASELINES = {
    "cpt": "77d52bdbcd0f48c0447788409d345fc593da8271c552932808ffa1c79229a02d",
    "mopso": "7a22320834b89b7bf555e3cffcf4c26e2827557066ca745d1e73dbcdd3d5c0a0",
    "nsga2": "168620c15677658a6537919eb4101fbc305821ae7a7c835099be8c74fd6a5880",
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# 在全新解释器内拒绝导入其他启发式算法，避免模块缓存掩盖间接依赖。
CLI_CHECK = r'''
import csv
import importlib
import importlib.abc
import json
from pathlib import Path
import shutil
import sys

root, method, mode, destination = sys.argv[1:]
root, destination = Path(root), Path(destination)
effective = "nsga2" if method == "naga2" else method
selected = "cpt_qlmopso" if effective == "cpt-qlmopso" else effective
blocked = {"rlhha", "mopso", "moead", "nsga2", "cpt_qlmopso", "improve_rlhha"} - {selected}

class BlockOtherAlgorithms(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.rsplit(".", 1)[-1] in blocked:
            raise AssertionError("Unexpected algorithm import: " + fullname)
        return None

sys.meta_path.insert(0, BlockOtherAlgorithms())
sys.path.insert(0, str(root if mode == "package" else root / "src"))
runner = importlib.import_module("src.run_experiments" if mode == "package" else "run_experiments")
shutil.copytree(root / "data", destination / "data")
indicators = importlib.import_module("src.indicators" if mode == "package" else "indicators")
model = importlib.import_module("src.model" if mode == "package" else "model")
config = indicators.default_config(1, model.data_loader(destination / "data/instances/ins_01.json"))
config.update(calibrated=True, source="frozen_pilot_fronts", scale=10.0, ideal=[1.0,0.0], ideal_source="manual")
config["hv"].update(source="manual_fixed_bounds", lower=[0.0,0.0], upper=[1.0,1000.0])
config_path = destination / "data" / indicators.METRIC_CONFIG_DIR / "ins_01.json"
config_path.parent.mkdir(parents=True, exist_ok=True)
config_path.write_text(json.dumps(config), encoding="utf-8")
runner.PROJECT_ROOT = destination
runner.CATALOG_PATH = destination / "data/instances.csv"
sys.argv = ["run_experiments.py", "--method", method, "--instance", "1", "--time-limit", "0.03", "--quiet"]
assert runner.main() == 0
suffix = "_cpt_qlmopso" if effective == "cpt-qlmopso" else "_" + effective
result = destination / "results/solutions/ins_01" / (effective + ".csv")
with result.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.reader(file))
assert len(rows) == 2 and len(rows[0]) == len(rows[1]) == 11
record = dict(zip(*rows))
expected_seed = str(runner.get_default_seed(runner.load_solver(effective)))
assert record["seed"] == expected_seed and "data_seed" not in record
assert record["Experiment Time"] != "NA" and float(record["CPU时间(秒)"]) >= 0
assert int(record["gen"]) >= 0
assert float(record["GD"]) >= 0 and record["SP"] != ""
assert float(record["HV"]) > 0 and "SM" not in record
assert {"pareto_size", "metric_config_id", "metric_status", "status"}.isdisjoint(record)
assert (destination / "results/logs" / ("ins_01" + suffix + "_seed" + expected_seed + ".log")).exists()
assert list((destination / "results/pareto/ins_01" / effective).glob("seed*_gen*_*.csv"))
if effective == "rlhha":
    log = destination / "results/logs" / (("ins_01_rlhha_seed" + expected_seed + ".log"))
    assert "learning_feedback=HV_SP" in log.read_text(encoding="utf-8")
    history = log.with_name(log.stem + "_history.csv")
    with history.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        assert "cpv_delta" not in reader.fieldnames and "hv_before" in reader.fieldnames
        for row in reader:
            assert abs(float(row["reward"]) - (float(row["hv_reward"]) + 0.2 * float(row["sp_reward"]))) < 1e-12
assert not any(name.rsplit(".", 1)[-1] in blocked for name in sys.modules)
print("IMPORT_ISOLATION_OK")
'''


class AlgorithmIndependenceTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def test_evaluation_is_deterministic_and_stateless(self):
        original_data = copy.deepcopy(self.data)
        global_random_state = random.getstate()
        evaluator = ScheduleEvaluator(self.data)
        position = [12.0, 5.0, 22.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        first = evaluator.evaluate(position)
        self.assertEqual(
            fingerprint(first.__dict__),
            "d5df15b38b7ec7cf55c223a75d6a1a12ddc93ef0d50779704321ec6b3838a404",
        )
        first.plan["schedule"].clear()
        second = evaluator.evaluate(position)
        self.assertEqual(len(second.plan["schedule"]), 5)
        self.assertIsNot(first.position, second.position)
        self.assertEqual(self.data, original_data)
        self.assertEqual(random.getstate(), global_random_state)
        self.assertFalse(hasattr(evaluator, "solve"))
        self.assertFalse(hasattr(evaluator, "rng"))

    def test_search_results_match_fixed_seed_baselines(self):
        for name, solver_class, kwargs in ALGORITHMS:
            with self.subTest(algorithm=name):
                outcome = solver_class(self.data, seed=19, **kwargs).solve()
                front = outcome.get("archive", outcome.get("pareto_front"))
                actual = [(item.position, item.z1, item.z2, item.plan) for item in front]
                if name == "rlhha":
                    repeated = solver_class(self.data, seed=19, **kwargs).solve()["pareto_front"]
                    self.assertEqual(fingerprint(actual), fingerprint([(p.position, p.z1, p.z2, p.plan) for p in repeated]))
                else:
                    self.assertEqual(fingerprint(actual), BASELINES[name])

    def test_new_runs_do_not_share_random_or_search_state(self):
        instances = [solver_class(self.data, seed=19, **kwargs) for _, solver_class, kwargs in ALGORITHMS]
        original_data = copy.deepcopy(self.data)
        global_random_state = random.getstate()
        rng_states = [solver.rng.getstate() for solver in instances]
        for index, solver in enumerate(instances):
            self.assertIsInstance(solver.evaluator, ScheduleEvaluator)
            self.assertTrue(all(solver.evaluator is not other.evaluator for other in instances if other is not solver))
            outcome = solver.solve()
            fresh = ALGORITHMS[index][1](self.data, seed=19, **ALGORITHMS[index][2]).solve()
            self.assertEqual(outcome["selected"], fresh["selected"])
            for pending in range(index + 1, len(instances)):
                self.assertEqual(instances[pending].rng.getstate(), rng_states[pending])
        self.assertEqual(random.getstate(), global_random_state)
        self.assertEqual(self.data, original_data)

    def test_commands_work_with_other_heuristic_imports_blocked(self):
        for method in ("rlhha", "mopso", "moead", "nsga2", "naga2", "cpt-qlmopso"):
            for mode in ("script", "package"):
                with self.subTest(method=method, mode=mode), tempfile.TemporaryDirectory() as directory:
                    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
                    result = subprocess.run(
                        [sys.executable, "-B", "-c", CLI_CHECK, str(ROOT), method, mode, directory],
                        cwd=ROOT, env=environment, capture_output=True, text=True,
                        encoding="utf-8", timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("IMPORT_ISOLATION_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
