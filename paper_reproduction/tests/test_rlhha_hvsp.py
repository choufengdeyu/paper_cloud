"""码头 RLHHA 的 HV/SP 学习与独立输出契约。"""
import csv
import inspect
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from src import rlhha
from src.archive_ql import ArchiveQL
from src.model import data_loader
from src.schedule_evaluator import Evaluation

ROOT = Path(__file__).resolve().parents[1]
SOLVERS = ((rlhha, rlhha.RLHHA),)


class HVSPTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def test_six_states_continuous_reward_and_bellman_equation(self):
        for prior_stall, dh, bucket in ((5, .003, 0), (0, 0, 1), (4, 0, 2)):
            for ds in (-.01, .01):
                q = ArchiveQL(random.Random(1))
                q.table[:] = [[1.0]*8 for _ in range(6)]
                row = q.update(0, 3, (.5, .2), (.5+dh, .2-ds), .2, .8,
                               stagnation=prior_stall, use_spacing=True)
                reward = math.tanh(dh / .0121) + .2 * math.tanh(ds / .02)
                self.assertEqual(row["next_state"], 2*bucket + int(ds < 0))
                self.assertAlmostEqual(row["reward"], reward)
                self.assertAlmostEqual(q.table[0][3], 1+.2*(reward+.8-1))
                self.assertEqual(q.table[0][0], 1)
        self.assertLess(q.feedback((.5, .2), (.501, .2))["reward"],
                        q.feedback((.5, .2), (.51, .2))["reward"])
        self.assertEqual(q.feedback((1, None), (1, .2))["reward"], 0)
        self.assertEqual(q.feedback((1, .2), (1, 0), use_spacing=False)["reward"], 0)

    def test_generational_metrics_use_fixed_frame_and_real_archives(self):
        for module, cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__):
                a = cls(self.data, population_size=6, generations=5, seed=19).solve()
                b = cls(self.data, population_size=6, generations=5, seed=19).solve()
                self.assertEqual(a["history"], b["history"])
                self.assertEqual(a["selected"], b["selected"])
                self.assertIn(a["selected"], a["pareto_front"])
                previous = a["initial_metrics"]
                for row in a["history"]:
                    self.assertEqual((row["hv_before"], row["sp_before"]), previous)
                    self.assertGreaterEqual(row["hv_after"]+1e-12, row["hv_before"])
                    self.assertAlmostEqual(row["reward"], row["hv_reward"]+.2*row["sp_reward"])
                    previous = (row["hv_after"], row["sp_after"])
                self.assertEqual(previous, ArchiveQL.metrics(a["pareto_front"], a["learning_cost_scale"]))
                self.assertFalse(any("cpv" in key.lower() for key in a))
                self.assertNotIn("cpv", inspect.getsource(module).lower())

    def test_zero_generations_and_infeasible_initial_population(self):
        for module, cls in SOLVERS:
            solver = cls(self.data, population_size=2, generations=0)
            result = solver.solve()
            self.assertEqual(result["history"], [])
            self.assertEqual(result["initial_metrics"], result["final_metrics"])
            solver = cls(self.data, population_size=2, generations=2)
            invalid = Evaluation([0.5]*solver.dimension, 0, 1e12, {"feasible":False})
            with patch.object(solver, "_evaluate", return_value=invalid):
                result = solver.solve()
            self.assertIsNone(result["selected"])
            self.assertEqual(result["final_metrics"], (0,None))
            self.assertTrue(all(row["reward"] == 0 for row in result["history"]))

    def test_wrappers_write_only_hvsp_learning_fields(self):
        for module, cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                solver = cls(self.data, population_size=6, generations=3, seed=19)
                with patch.object(module, cls.__name__, return_value=solver):
                    result = module.solve_instance(1,self.data,root/"results/logs/check.log",
                                                   root/"results/solutions/check.csv",seed=19,show_console=False)
                text = (root/"results/logs/check.log").read_text(encoding="utf-8")
                self.assertNotIn("cpv", text.lower())
                self.assertIn("learning_feedback=HV_SP",text)
                self.assertIn("q_table_shape=6x8",text)
                with Path(result["history_path"]).open(encoding="utf-8-sig",newline="") as file:
                    rows=list(csv.DictReader(file))
                self.assertEqual(len(rows),3)
                for row in rows:
                    self.assertFalse(any("cpv" in name.lower() for name in row))
                    self.assertAlmostEqual(float(row["reward"]), float(row["hv_reward"])+.2*float(row["sp_reward"]))
                self.assertIn("metrics", result)
