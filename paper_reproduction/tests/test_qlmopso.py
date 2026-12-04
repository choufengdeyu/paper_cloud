"""验证参数动作、支配奖励、时间限制与 QLMOPSO 实验输出。"""

import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.indicators import METRIC_CONFIG_DIR
from src.model import data_loader
from src.qlmopso import QLMOPSO, solve_instance
from src.schedule_evaluator import Evaluation


ROOT = Path(__file__).resolve().parents[1]
INSTANCE = ROOT / "data/instances/ins_01.json"


def point(z1, z2, feasible=True, position=()):
    return Evaluation(list(position), z1, z2, {"feasible": feasible})


class QLMOPSOTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(INSTANCE)

    def test_reward_counts_strict_dominance_and_feasible_recovery(self):
        old = point(0.6, 10)
        self.assertTrue(QLMOPSO._improves(point(0.7, 10), old))
        self.assertTrue(QLMOPSO._improves(point(0.6, 9), old))
        self.assertTrue(QLMOPSO._improves(old, point(1, 0, False)))
        for candidate in (point(0.6, 10), point(0.7, 11), point(0.5, 11),
                          point(1, 0, False), point(math.nan, 0)):
            self.assertFalse(QLMOPSO._improves(candidate, old))

    def test_improvement_states_and_bellman_update(self):
        for improved, evaluated, expected in ((0, 10, 0), (1, 6, 1), (1, 5, 2), (2, 3, 2)):
            for terminal in (False, True):
                solver = QLMOPSO(self.data)
                solver.q_table[0][1] = 0.4
                solver.q_table[expected][2] = 0.6
                row = solver._learn(0, 1, improved, evaluated, terminal)
                reward = improved / evaluated
                self.assertEqual(row["next_state"], expected)
                self.assertEqual(row["reward"], reward)
                self.assertAlmostEqual(row["q_after"], 0.4 + 0.2 * (reward + (0 if terminal else 0.48) - 0.4))
                self.assertEqual(solver.q_table[0][1], row["q_after"])
                self.assertEqual(solver.q_table[expected][2], 0.6)

    def test_all_parameter_actions_enter_the_velocity_formula(self):
        solver = QLMOPSO(self.data)
        position = [(low + high) / 2 for low, high in solver.bounds]
        spans = [high - low for low, high in solver.bounds]
        personal = point(1, 10, position=[x + 0.04 * span for x, span in zip(position, spans)])
        leader = point(0.9, 9, position=[x - 0.02 * span for x, span in zip(position, spans)])
        for action, (w, c1, c2) in enumerate(solver.ACTIONS):
            velocity = [0.02 * span for span in spans]
            with patch.object(solver.rng, "random", return_value=0.5):
                candidate = solver._move(position, velocity, personal, leader, action)
            for value, new_value, span in zip(position, candidate, spans):
                self.assertAlmostEqual(new_value, value + span * (0.02 * w + 0.02 * c1 - 0.01 * c2))

    def test_one_action_per_generation_and_reward_before_pbest_update(self):
        solver = QLMOPSO(self.data, particles=4, iterations=1)
        objectives = iter([
            (0.5, 10, True), (0.5, 10, True), (0.5, 10, True), (0, 1e12, False),
            (0.7, 9, True), (0.5, 10, True), (0.7, 11, True), (0.4, 10, True),
        ])

        def evaluate(position):
            return point(*next(objectives), position=position)

        with patch.object(solver, "_evaluate", side_effect=evaluate), \
             patch.object(solver, "_choose_action", return_value=4) as choose, \
             patch.object(solver, "_move", wraps=solver._move) as move:
            result = solver.solve()
        choose.assert_called_once_with(0, 0.3)
        self.assertEqual([call.args[-1] for call in move.call_args_list], [4] * 4)
        row, = result["history"]
        self.assertEqual((row["improved"], row["evaluated"], row["reward"]), (2, 4, 0.5))
        self.assertTrue(row["terminal"])

    def test_reproducible_learning_archive_and_bounds(self):
        solver = QLMOPSO(self.data, particles=12, iterations=8, archive_size=3, seed=19)
        first = solver.solve()
        second = solver.solve()
        for key in ("selected", "pareto_front", "history", "iterations"):
            self.assertEqual(first[key], second[key])
        self.assertEqual(first["iterations"], 8)
        self.assertAlmostEqual(first["history"][-1]["epsilon"], 0.05)
        self.assertIn(first["selected"], first["pareto_front"])
        self.assertLessEqual(len(first["pareto_front"]), 3)
        for member in first["pareto_front"]:
            self.assertTrue(member.plan["feasible"])
            self.assertFalse(any(solver._improves(other, member) for other in first["pareto_front"]))
            for value, (low, high) in zip(member.position, solver.bounds):
                self.assertLessEqual(low, value)
                self.assertLessEqual(value, high)

    def test_timeout_keeps_partial_generation_and_uses_actual_denominator(self):
        solver = QLMOPSO(self.data, particles=2, iterations=5)
        clock = [0.0]

        def evaluate(position):
            clock[0] += 1.0
            return point(0.1 * clock[0], 10 - clock[0], position=position)

        with patch("src.qlmopso.time.perf_counter", side_effect=lambda: clock[0]), \
             patch.object(solver, "_evaluate", side_effect=evaluate) as evaluated:
            result = solver.solve(time_limit=2.5)
        self.assertEqual(evaluated.call_count, 3)
        row, = result["history"]
        self.assertEqual((row["evaluated"], row["improved"], row["reward"]), (1, 1, 1.0))
        self.assertTrue(row["terminal"])
        self.assertAlmostEqual(result["selected"].z1, 0.3)

    def test_no_feasible_solution_does_not_save_penalty_objectives(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(QLMOPSO, "_evaluate", side_effect=lambda p: point(0, 1e12, False, p)):
            root = Path(directory)
            result = solve_instance(1, self.data, root / "results/logs/check.log",
                                    root / "results/solutions/qlmopso.csv", time_limit=0.02, show_console=False)
            self.assertEqual(result["status"], "NO_FEASIBLE_SOLUTION")
            self.assertEqual(result["pareto_front"], [])
            self.assertTrue(all(result["objectives"][key] is None for key in result["objectives"]))
            self.assertEqual(result["seed"], 1)

    def test_timeout_before_next_evaluation_removes_last_bootstrap(self):
        solver = QLMOPSO(self.data, particles=2, iterations=3)
        clock = [0.0]

        def evaluate(position):
            clock[0] += 1.0
            return point(0.1 * clock[0], 10 - clock[0], position=position)

        def choose(state, epsilon):
            if state == 0:
                solver.q_table[2][1] = 1.0
            else:
                clock[0] = 5.0
            return 0

        with patch("src.qlmopso.time.perf_counter", side_effect=lambda: clock[0]), \
             patch.object(solver, "_evaluate", side_effect=evaluate) as evaluated, \
             patch.object(solver, "_choose_action", side_effect=choose):
            result = solver.solve(time_limit=5.0)
        self.assertEqual(evaluated.call_count, 4)
        row, = result["history"]
        self.assertTrue(row["terminal"])
        self.assertEqual(row["next_state"], 2)
        self.assertAlmostEqual(row["q_after"], 0.2)
        self.assertAlmostEqual(solver.q_table[0][0], 0.2)

    def test_cli_saves_seed_compromise_metrics_and_history_in_temp_project(self):
        script = '''
import importlib
import sys
from pathlib import Path

source, target, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(source if mode == 'package' else source / 'src'))
runner = importlib.import_module('src.run_experiments' if mode == 'package' else 'run_experiments')
runner.PROJECT_ROOT = target
runner.CATALOG_PATH = target / 'data/instances.csv'
sys.argv = ['run_experiments.py', '--method', 'qlmopso', '--instance', '1',
            '--seed-start', '1', '--seed-end', '2', '--quiet']
assert runner.main() == 0
assert not {'mopso', 'cpt_qlmopso', 'rlhha', 'moead', 'nsga2'}.intersection(
    name.rsplit('.', 1)[-1] for name in sys.modules)
'''
        for mode in ("script", "package"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for source in (INSTANCE, ROOT / "data/instances.csv",
                               ROOT / "data" / METRIC_CONFIG_DIR / "ins_01.json"):
                    target = root / source.relative_to(ROOT)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                config = root / "data" / METRIC_CONFIG_DIR / "ins_01.json"
                before = config.read_bytes()
                completed = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", script,
                                            str(ROOT), str(root), mode],
                                           capture_output=True, encoding="utf-8", timeout=60, check=False)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                self.assertEqual(config.read_bytes(), before)
                with (root / "results/solutions/ins_01/qlmopso.csv").open(encoding="utf-8-sig", newline="") as file:
                    runs = list(csv.DictReader(file))
                self.assertEqual([row["seed"] for row in runs], ["1", "2"])
                for run in runs:
                    seed = run["seed"]
                    self.assertEqual((run["method"], run["gen"]), ("qlmopso", "100"))
                    self.assertTrue({"SP", "GD", "HV"}.issubset(run))
                    self.assertGreaterEqual(float(run["GD"]), 0)
                    (front,) = (root / "results/pareto/ins_01/qlmopso").glob(f"seed{seed}_gen100_*.csv")
                    with front.open(encoding="utf-8-sig", newline="") as file:
                        rows = list(csv.DictReader(file))
                    self.assertEqual({row["seed"] for row in rows}, {seed})
                    self.assertIn((run["Z1"], run["Z2"]), {(row["Z1"], row["Z2"]) for row in rows})
                    log = root / f"results/logs/ins_01_qlmopso_seed{seed}.log"
                    self.assertIn(f"seed={seed}\n", log.read_text(encoding="utf-8-sig"))
                    with log.with_name(f"{log.stem}_history.csv").open(encoding="utf-8-sig", newline="") as file:
                        history = list(csv.DictReader(file))
                    self.assertEqual(len(history), 100)
                    for entry in history:
                        self.assertEqual(float(entry["reward"]), int(entry["improved"]) / int(entry["evaluated"]))
                        self.assertEqual(tuple(float(entry[key]) for key in ("w", "c1", "c2")),
                                         QLMOPSO.ACTIONS[int(entry["action"])])


if __name__ == "__main__":
    unittest.main()
