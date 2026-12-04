"""验证 MOEA/D 分解、邻域协作、变异边界、独立状态及输出接口。"""

from copy import deepcopy
import csv
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from src.model import data_loader
from src.moead import MOEAD, solve_instance
from src.schedule_evaluator import Evaluation


ROOT = Path(__file__).resolve().parents[1]


def point(z1, z2, feasible=True, position=None):
    return Evaluation([] if position is None else list(position), z1, z2, {"feasible": feasible})


class MOEADTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")
        self.solver = MOEAD(self.data, population_size=8, generations=3, neighborhood_size=3, seed=19)

    def test_weights_and_nearest_neighborhoods(self):
        self.assertEqual(self.solver.weights[0], (0.0, 1.0))
        self.assertEqual(self.solver.weights[-1], (1.0, 0.0))
        for index, weight in enumerate(self.solver.weights):
            self.assertAlmostEqual(sum(weight), 1.0)
            self.assertIn(index, self.solver.neighborhoods[index])
            self.assertEqual(len(self.solver.neighborhoods[index]), 3)
            distances = [sum((left - right) ** 2 for left, right in zip(weight, other)) for other in self.solver.weights]
            self.assertEqual(self.solver.neighborhoods[index], sorted(range(8), key=lambda item: distances[item])[:3])
        self.assertEqual(MOEAD(self.data, population_size=2).neighborhood_size, 2)

    def test_tchebycheff_direction_scale_and_invalid_penalties(self):
        self.solver._update_reference(point(1.0, 0.0))
        self.solver._update_reference(point(0.0, 100.0))
        self.solver._update_reference(point(0.0, 1e12, False))
        self.assertEqual(self.solver.ideal, [-1.0, 0.0])
        self.assertEqual(self.solver.observed_max, [0.0, 100.0])
        candidate = point(0.8, 10.0)
        self.assertEqual(self.solver._costs(candidate), (-0.8, 10.0))
        self.assertAlmostEqual(self.solver._tchebycheff(candidate, (0.5, 0.5)), 0.1)
        self.assertEqual(self.solver._tchebycheff(point(0, 1e12, False), (0.5, 0.5)), float("inf"))

    def test_neighbors_use_their_own_decomposition_weights(self):
        solver = MOEAD(self.data, population_size=5, neighborhood_size=3, seed=19)
        solver.ideal, solver.observed_max = [-1.0, 0.0], [0.0, 10.0]
        population = [point(0.5, 5.0) for _ in range(5)]
        original = list(population)
        candidate = point(0.9, 7.0)
        solver._update_neighbors(population, 2, candidate)
        # 此子代改善 Z1 但恶化 Z2，只应改善邻域内侧重 Z1 的子问题。
        for index in range(5):
            self.assertIs(population[index], candidate if index == 3 else original[index])
        solver._update_neighbors(population, 2, point(0, 1e12, False))
        self.assertIs(population[3], candidate)

    def test_archive_filters_invalid_dominated_and_duplicate_points(self):
        archive = []
        candidates = [point(0.5, 5), point(0.8, 8), point(0.5, 5), point(0.4, 9), point(0, 1e12, False)]
        for candidate in candidates:
            archive = self.solver._update_archive(archive, candidate)
        self.assertEqual([(item.z1, item.z2) for item in archive], [(0.5, 5), (0.8, 8)])
        archive = self.solver._update_archive(archive, point(0.9, 4))
        self.assertEqual([(item.z1, item.z2) for item in archive], [(0.9, 4)])

    def test_sbx_and_mutation_respect_bounds_without_modifying_parents(self):
        self.solver.crossover_rate = self.solver.mutation_rate = 1.0
        self.solver.upper[0] = self.solver.lower[0]
        parents = [point(0, 0, position=self.solver.lower), point(0, 0, position=self.solver.upper)]
        original = deepcopy(parents)
        for _ in range(100):
            child = self.solver._offspring(*parents)
            self.assertEqual(len(child), self.solver.dimension)
            for value, low, high in zip(child, self.solver.lower, self.solver.upper):
                self.assertLessEqual(low, value)
                self.assertLessEqual(value, high)
        self.assertEqual(parents, original)

    def test_solve_is_reproducible_and_returns_feasible_nondominated_archive(self):
        original = deepcopy(self.data)
        random_state = random.getstate()
        outcome = self.solver.solve()
        other = MOEAD(self.data, population_size=8, generations=3, neighborhood_size=3, seed=19).solve()
        self.assertEqual(outcome["selected"], other["selected"])
        self.assertEqual(outcome["pareto_front"], other["pareto_front"])
        self.assertEqual(outcome["generations"], 3)
        self.assertEqual(outcome["function_evaluations"], 8 * (3 + 1))
        self.assertEqual(len(outcome["population"]), 8)
        self.assertIn(outcome["selected"], outcome["pareto_front"])
        for item in outcome["pareto_front"]:
            self.assertTrue(item.plan["feasible"])
            self.assertEqual(item, self.solver.evaluator.evaluate(item.position))
            self.assertFalse(any(self.solver._dominates(other, item) for other in outcome["pareto_front"]))
        self.assertEqual(self.data, original)
        self.assertEqual(random.getstate(), random_state)

    def test_time_limit_stops_between_subproblems(self):
        with patch("src.moead.time.perf_counter", side_effect=[0.0, 0.0, 2.0, 2.0]):
            outcome = self.solver.solve(time_limit=1.0)
        self.assertEqual(outcome["generations"], 0)
        self.assertEqual(outcome["function_evaluations"], 9)
        self.assertTrue(outcome["selected"].plan["feasible"])

    def test_no_feasible_solution_is_not_reported_as_success(self):
        with patch.object(self.solver, "_evaluate", return_value=point(0, 1e12, False)):
            with self.assertRaisesRegex(ValueError, "未找到可行调度"):
                self.solver.solve(time_limit=0)

    def test_parameter_validation(self):
        for kwargs in (
            {"population_size": 1}, {"generations": 0}, {"neighborhood_size": 1},
            {"crossover_rate": -0.1}, {"crossover_rate": 1.1},
            {"mutation_rate": -0.1}, {"mutation_rate": 1.1},
            {"crossover_eta": 0}, {"mutation_eta": float("nan")},
        ):
            with self.subTest(parameters=kwargs), self.assertRaises(ValueError):
                MOEAD(self.data, **kwargs)
        for limit in (-1, float("inf"), float("nan")):
            with self.subTest(time_limit=limit), self.assertRaises(ValueError):
                self.solver.solve(limit)

    def test_solver_interface_saves_original_objectives_and_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = solve_instance(1, self.data, root / "logs/check.log", root / "solutions/check.csv", time_limit=0.1, show_console=False)
            with Path(result["solution_path"]).open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual(result["optimization_method"], "moead")
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(rows[0]), 11)
            record = dict(zip(*rows))
            self.assertEqual(record["seed"], "2026")
            self.assertEqual(record["GD"], "NA")
            self.assertEqual(record["SP"] == "NA", result["metrics"]["pareto_size"] < 2)
            self.assertIn("GD_PILOT_REQUIRED", result["metrics"]["metric_status"])
            self.assertEqual(record["HV"], "NA")
            self.assertIn("HV_PILOT_REQUIRED", result["metrics"]["metric_status"])
            self.assertTrue({"pareto_size", "metric_config_id", "metric_status", "status"}.isdisjoint(record))
            self.assertTrue(result["pareto_front"])
            self.assertTrue(Path(result["pareto_path"]).exists())
            self.assertEqual(record["method"], "moead")
            self.assertAlmostEqual(float(record["Z1"]), result["objectives"]["z1_original_value"], places=5)
            self.assertAlmostEqual(float(record["Z2"]), result["objectives"]["z2_operating_cost"], places=5)
            log = (root / "logs/check.log").read_text(encoding="utf-8")
            self.assertIn("decomposition=Tchebycheff", log)
            self.assertIn("function_evaluations=", log)


if __name__ == "__main__":
    unittest.main()
