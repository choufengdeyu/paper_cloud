"""唯一 RLHHA 的分段搜索、质量反馈、缓存及新旧命令入口回归测试。"""

from copy import deepcopy
from dataclasses import replace
import inspect
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.rlhha import RLHHA
from src.model import data_loader
from src.schedule_evaluator import Evaluation


ROOT = Path(__file__).resolve().parents[1]


def point(z1, z2, feasible=True):
    return Evaluation([], z1, z2, {"feasible": feasible})


CLI_CHECK = r'''
import csv
import importlib
import importlib.abc
import json
from pathlib import Path
import shutil
import sys

root, mode, method, destination = sys.argv[1:]
root, destination = Path(root), Path(destination)
blocked = {"improve_rlhha", "mopso", "nsga2", "cpt_qlmopso"}

class BlockOtherSearches(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.rsplit(".", 1)[-1] in blocked:
            raise AssertionError("Unexpected algorithm import: " + fullname)

sys.meta_path.insert(0, BlockOtherSearches())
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
sys.argv = ["run_experiments.py", "--method", method, "--instance", "1", "--time-limit", "0.1", "--seed", "19", "--quiet"]
assert runner.main() == 0
result = destination / "results/solutions/ins_01/rlhha.csv"
with result.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.reader(file))
assert len(rows) == 2 and len(rows[0]) == len(rows[1]) == 11
record = dict(zip(*rows))
assert record["seed"] == "19" and float(record["GD"]) >= 0 and "SP" in record
assert float(record["HV"]) > 0 and "SM" not in record
assert {"pareto_size", "metric_config_id", "metric_status", "status"}.isdisjoint(record)
assert rows[0][0] == "Experiment Time" and record["method"] == "rlhha"
assert 0 <= float(record["Z1"]) <= 1 and float(record["Z2"]) >= 0
log = (destination / "results/logs/ins_01_rlhha_seed19.log").read_text(encoding="utf-8")
assert "cache_hits=" in log and "schedule_evaluations=" in log
assert "learning_feedback=HV_SP" in log and "q_table_shape=6x8" in log
assert "parent_selection=uniform_feasible" in log
assert "population_selection=Pareto_then_crowding" in log
with (destination / "results/logs/ins_01_rlhha_seed19_history.csv").open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    assert "cpv_delta" not in reader.fieldnames and "hv_before" in reader.fieldnames
    assert "q_before" in reader.fieldnames and "q_after" in reader.fieldnames
    for row in reader:
        assert abs(float(row["reward"]) - (float(row["hv_reward"]) + 0.2 * float(row["sp_reward"]))) < 1e-12
assert not (destination / "results/solutions/rlhha.csv").exists()
assert not any(name.rsplit(".", 1)[-1] in blocked for name in sys.modules)
'''


class RLHHATests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")
        self.solver = RLHHA(self.data, population_size=5, generations=3, seed=19)
        self.left = [12.2, 5.1, 22.2, 0.1, 0.2, 0.3, 0.4, 0.5]
        self.right = [15.1, 8.1, 18.1, 0.9, 0.8, 0.7, 0.6, 0.5]

    def test_all_actions_modify_only_the_selected_block(self):
        original = deepcopy((self.left, self.right))
        for action in range(8):
            for block in self.solver.blocks:
                with self.subTest(action=action, block=block):
                    for _ in range(10):
                        children = self.solver._vary_pair(action, self.left, self.right, block)
                        for child, parent in zip(children, (self.left, self.right)):
                            self.assertEqual(len(child), len(parent))
                            for axis, (value, low, high) in enumerate(zip(
                                child, self.solver.evaluator.lower, self.solver.evaluator.upper
                            )):
                                self.assertLessEqual(low, value)
                                self.assertLessEqual(value, high)
                                if not block[0] <= axis < block[1]:
                                    self.assertEqual(value, parent[axis])
        self.assertEqual((self.left, self.right), original)

    def test_flip_with_two_positions_reverses_both_endpoints(self):
        child, _ = self.solver._vary_pair(5, self.left, self.right, (3, 5))
        self.assertEqual(child[3:5], [0.2, 0.1])

    def test_no_direct_tasks_does_not_create_an_empty_operator_block(self):
        data = replace(self.data, I2=[], K2=self.data.K2[:2], K3=self.data.K3[:1])
        solver = RLHHA(data, population_size=3, generations=1)
        self.assertTrue(all(begin < end for begin, end in solver.blocks))
        population = [solver._evaluate([
            solver.rng.uniform(low, high) for low, high in zip(solver.evaluator.lower, solver.evaluator.upper)
        ]) for _ in range(3)]
        for action in range(8):
            parents, children = solver._apply_action(action, population)
            self.assertEqual(len(parents), 3)
            self.assertEqual(len(children), 3)
            self.assertTrue(all(any(parent is item for item in population) for parent in parents))

    def test_cache_keys_use_decoded_plan_and_keep_current_position(self):
        second = [12.4, 5.2, 22.4, 0.11, 0.22, 0.33, 0.44, 0.55]
        expected = self.solver.evaluator.evaluate(second)
        with patch.object(self.solver.evaluator, "evaluate", wraps=self.solver.evaluator.evaluate) as evaluate:
            first = self.solver._evaluate(self.left)
            first.plan["schedule"].clear()
            cached = self.solver._evaluate(second)
            self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(cached, expected)
        self.assertEqual(cached.position, second)
        self.assertIsNot(cached.position, second)
        cached.plan["schedule"].clear()
        self.assertEqual(len(self.solver._evaluate(second).plan["schedule"]), 5)
        self.assertEqual(self.solver.cache_hits, 2)

    def test_cache_is_bounded_uses_lru_and_can_be_disabled(self):
        solver = RLHHA(self.data, cache_size=2)
        other, third = list(self.left), list(self.left)
        other[0], third[0] = 13, 14
        for position in (self.left, other, self.left, third, self.left, other):
            solver._evaluate(position)
        self.assertEqual(len(solver._cache), 2)
        self.assertEqual((solver.cache_hits, solver.cache_misses), (2, 4))
        disabled = RLHHA(self.data, cache_size=0)
        disabled._evaluate(self.left)
        disabled._evaluate(self.left)
        self.assertEqual((disabled.cache_hits, disabled.cache_misses, len(disabled._cache)), (0, 2, 0))

    def test_vehicle_ranks_affect_assignments_and_cache_keys(self):
        from src.schedule_evaluator import ScheduleEvaluator

        data = replace(self.data, K2=self.data.K2[:2], K3=self.data.K3[:2])
        solver = RLHHA(data)
        evaluator = solver.evaluator
        base = self.left + [0.0] * (solver.dimension - len(self.left))
        greedy = solver._evaluate(base)
        plain = ScheduleEvaluator(data).evaluate(self.left)
        self.assertEqual((greedy.z1, greedy.z2, greedy.plan), (plain.z1, plain.z2, plain.plan))
        for axes in (evaluator.agv_rank_axes, evaluator.it_rank_axes):
            alternate = list(base)
            # At the second dispatch, rank 1 reuses the first vehicle instead of opening a new route.
            order = evaluator._decode(base)[2]
            second_task = [task for task in order if task in axes][1]
            alternate[axes[second_task]] = 1.0
            self.assertNotEqual(solver._decode_key(base), solver._decode_key(alternate))
            value = solver._evaluate(alternate)
            self.assertTrue(value.plan["feasible"])
            self.assertNotEqual((value.z1, value.z2), (greedy.z1, greedy.z2))
            for kind, fleet in (("agv", data.K2), ("it", data.K3)):
                self.assertEqual({row[kind]["vehicle"] for row in value.plan["schedule"] if row[kind]}, set(fleet))
        self.assertEqual(solver.cache_misses, 3)

    def test_zero_generations_and_no_feasible_solution(self):
        solver = RLHHA(self.data, population_size=2, generations=0)
        self.assertEqual(solver.solve()["history"], [])
        solver = RLHHA(self.data, population_size=2, generations=2)
        invalid = Evaluation([0.5]*len(solver.evaluator.lower), 0, 1e12, {"feasible": False})
        with patch.object(solver, "_evaluate", return_value=invalid):
            result = solver.solve()
        self.assertIsNone(result["selected"])
        self.assertNotIn("selected_cpv", result)
        self.assertEqual(result["pareto_front"], [])
        self.assertTrue(all(row["reward"] == 0 for row in result["history"]))

    def test_cache_does_not_change_search_and_runs_have_separate_state(self):
        data_copy, rng_state = deepcopy(self.data), random.getstate()
        outcomes = [RLHHA(self.data, population_size=8, generations=12, seed=19,
                                cache_size=size).solve() for size in (0, 20)]
        self.assertEqual(outcomes[0]["selected"], outcomes[1]["selected"])
        self.assertEqual(outcomes[0]["pareto_front"], outcomes[1]["pareto_front"])
        for outcome in outcomes:
            self.assertEqual(outcome["generations"], 12)
            self.assertEqual(outcome["cache_stats"]["evaluation_requests"], 8 + sum(
                row["offspring_count"] - row["noop_offspring"] for row in outcome["history"]))
            self.assertEqual(outcome["cache_stats"]["evaluation_requests"],
                             outcome["cache_stats"]["cache_hits"] + outcome["cache_stats"]["schedule_evaluations"])
            self.assertIn(outcome["selected"], outcome["pareto_front"])
            for row in outcome["history"]:
                self.assertIn(row["next_state"], range(6))
                self.assertAlmostEqual(row["reward"], row["hv_reward"] + 0.2 * row["sp_reward"])
                self.assertIn("sp_before", row)
        self.assertGreater(outcomes[1]["cache_stats"]["cache_hits"], 0)
        self.assertEqual(random.getstate(), rng_state)
        self.assertEqual(self.data, data_copy)
        fresh = RLHHA(self.data)
        self.assertFalse(fresh._cache)
        self.assertEqual(fresh.generations, inspect.signature(RLHHA).parameters["generations"].default)

    def test_departure_refinement_reduces_cost_without_changing_ayc_or_it(self):
        baseline = self.solver._evaluate(self.left)
        original = deepcopy(baseline)
        refined = self.solver._evaluate_candidate(self.left)
        self.assertEqual(baseline, original)
        self.assertEqual(refined.z1, baseline.z1)
        self.assertAlmostEqual(refined.z2, 4.1644749, places=7)
        self.assertLess(refined.z2, baseline.z2)
        self.assertEqual(refined.plan["ship_delay"], baseline.plan["ship_delay"])
        self.assertEqual(refined.plan["train_delay"], baseline.plan["train_delay"])
        for before, after in zip(baseline.plan["schedule"], refined.plan["schedule"]):
            for key in ("task", "ayc", "bay", "arrival", "start", "finish", "wait1_max", "it"):
                self.assertEqual(before[key], after[key])
            if before["agv"]:
                self.assertGreaterEqual(after["agv"]["start"], before["agv"]["start"])
                self.assertEqual(after["agv"]["finish"], before["agv"]["finish"])
                self.assertAlmostEqual(max(after["agv"]["o"] - after["arrival"], 0),
                                       before["agv"]["ayc_wait"])
        self.assertEqual(self.solver._evaluate(self.left), baseline)

    def test_departure_refinement_does_not_increase_existing_ship_delay(self):
        ends = dict(self.data.A_end)
        ends.update({ship: 0.0 for ship in self.data.U2})
        solver = RLHHA(replace(self.data, A_end=ends))
        baseline, refined = solver._evaluate(self.left), solver._evaluate_candidate(self.left)
        self.assertGreater(baseline.plan["ship_delay"], 0)
        self.assertEqual(refined.plan, baseline.plan)
        self.assertEqual(refined.z2, baseline.z2)

    def test_cache_copy_isolates_nested_vehicle_and_summary_data(self):
        expected = self.solver.evaluator.evaluate(self.left)
        value = self.solver._evaluate(self.left)
        value.plan["schedule"][0]["agv"]["h"] = -1
        value.plan["waits"]["agv"] = -1
        for key in ("ayc_empty_distance", "ayc_task_count", "ayc_makespan"):
            value.plan[key].clear()
        self.assertEqual(self.solver._evaluate(self.left), expected)
        cached = self.solver._evaluate(self.left)
        cached.plan["schedule"][0]["agv"]["h"] = -2
        self.assertEqual(self.solver._evaluate(self.left), expected)

    def test_refresh_deduplicates_decoded_schedules_before_filling_population(self):
        self.solver.population_size = 2
        alias = [12.4, 5.2, 22.4, 0.11, 0.22, 0.33, 0.44, 0.55]
        alternative = list(self.left)
        alternative[1] = 6
        candidates = [self.solver._evaluate_candidate(position)
                      for position in (self.left, alias, alternative)]
        survivors = self.solver._refresh(candidates)
        self.assertEqual(len({self.solver._decode_key(item.position) for item in survivors}), 2)

    def test_refresh_keeps_both_objective_extremes(self):
        self.solver.population_size = 3
        candidates = [point(.95, 90), point(.8, 30), point(.5, 10), point(.2, 2), point(.1, 1)]
        survivors = self.solver._refresh(candidates)
        self.assertIn(candidates[0], survivors)
        self.assertIn(candidates[-1], survivors)

    def test_sorted_archive_matches_pairwise_dominance_with_ties_and_invalid_points(self):
        rng = random.Random(23)
        candidates = [point(rng.randrange(11)/10, rng.randrange(11)) for _ in range(150)]
        candidates += [candidates[0], point(1, 0, False), point(math.nan, 0), point(1, math.inf)]
        unique = {}
        for item in candidates:
            if item.plan["feasible"] and math.isfinite(item.z1) and math.isfinite(item.z2):
                unique.setdefault((item.z1, item.z2), item)
        expected = [item for item in unique.values() if not any(
            self.solver._dominates(other, item) for other in unique.values())]
        self.assertEqual(self.solver._archive(candidates), expected)

    def test_priority_insertion_changes_task_order_even_with_equal_keys(self):
        position = list(self.left)
        begin = self.solver.evaluator.priority_offset
        position[begin:] = [.5] * (len(position)-begin)
        before = self.solver._decode_key(position)
        for child in self.solver._vary_pair(3, position, position, (begin, len(position))):
            self.assertNotEqual(self.solver._decode_key(child), before)
            self.assertEqual(child[:begin], position[:begin])
            self.assertTrue(all(0 <= value <= 1 for value in child[begin:]))

    def test_unchanged_crossover_retries_without_extra_schedule_evaluations(self):
        parent = self.solver._evaluate_candidate(self.left)
        requests = self.solver.evaluation_requests
        with patch.object(self.solver, "_vary_pair",
                          side_effect=lambda action, left, right, block: (list(left), list(right))) as vary:
            parents, children = self.solver._apply_action(0, [parent, parent])
        self.assertEqual(len(children), self.solver.population_size)
        self.assertEqual(self.solver.evaluation_requests, requests)
        self.assertEqual(self.solver._noop_offspring, len(children))
        self.assertTrue(all(item is parent for item in children))
        self.assertGreater(vary.call_count, len(children))
        self.assertTrue(all(call.args[0] == 0 for call in vary.call_args_list))
        self.assertTrue(all(item is parent for item in parents))

    def test_time_limit_is_checked_during_initialization(self):
        solver = RLHHA(self.data, population_size=5, generations=10)
        clock, evaluate = [0.0], solver._evaluate

        def timed_evaluate(position):
            value = evaluate(position)
            clock[0] += 1.0
            return value

        with patch("src.rlhha.time.perf_counter", side_effect=lambda: clock[0]), \
                patch.object(solver, "_evaluate", side_effect=timed_evaluate):
            result = solver.solve(time_limit=1.0)
        self.assertEqual(result["cache_stats"]["evaluation_requests"], 1)
        self.assertEqual(result["generations"], 0)
        self.assertIsNone(solver._deadline)

    def test_time_limit_keeps_partial_offspring_and_matching_parent_feedback(self):
        solver = RLHHA(self.data, population_size=2, generations=10)
        solver.blocks = ((0, 1),)
        clock, evaluate = [0.0], solver._evaluate

        def timed_evaluate(position):
            value = evaluate(position)
            clock[0] += 1.0
            return value

        def novel_pair(action, first, second, block):
            boundary = next(bay for bay in range(int(solver.evaluator.lower[0]), int(solver.evaluator.upper[0]) + 1)
                            if bay not in (first[0], second[0]))
            return [boundary, *first[1:]], [boundary, *second[1:]]

        with patch("src.rlhha.time.perf_counter", side_effect=lambda: clock[0]), \
                 patch.object(solver, "_evaluate", side_effect=timed_evaluate), \
                 patch.object(solver, "_vary_pair", side_effect=novel_pair):
            result = solver.solve(time_limit=2.5)
        self.assertEqual(result["cache_stats"]["evaluation_requests"], 3)
        self.assertEqual(result["generations"], 1)
        self.assertEqual(result["history"][0]["offspring_count"], 1)
        self.assertAlmostEqual(result["history"][0]["reward"], result["history"][0]["hv_reward"] + 0.2 * result["history"][0]["sp_reward"])

    def test_exploration_decays_and_rejects_invalid_time_limits(self):
        solver = RLHHA(self.data, population_size=4, generations=5)
        history = solver.solve()["history"]
        self.assertEqual(history[0]["epsilon"], solver.epsilon)
        self.assertAlmostEqual(history[-1]["epsilon"], .2*solver.epsilon)
        self.assertTrue(all(1 <= row["unique_offspring"] <= row["offspring_count"] for row in history))
        for limit in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                solver.solve(limit)

    def test_low_level_block_feedback_uses_hv_sp(self):
        parents = [point(.2, 8), point(.4, 6)]
        children = [point(.6, 4), point(.8, 2)]
        solver = RLHHA(self.data, population_size=2, generations=1)
        solver.epsilon = 0
        solver.q_table[:] = [[0.0]*8 for _ in range(9)]
        expected = solver.controller.feedback(solver.controller.metrics(solver._archive(parents), 6),
                                              solver.controller.metrics(solver._archive(children), 6))["reward"]

        def apply(action, population):
            solver._offspring_blocks = [0, 0]
            return parents, children

        with patch.object(solver, "_evaluate", side_effect=parents), \
                patch.object(solver, "_apply_action", side_effect=apply):
            solver.solve()
        self.assertAlmostEqual(solver._block_scores[0][0], solver.alpha*expected)
        self.assertTrue(all(value == 0 for value in solver._block_scores[0][1:]))

    def test_cli_supports_both_names_and_import_modes_without_other_searches(self):
        for mode in ("script", "package"):
            for method in ("rlhha", "improve-rlhha", "improve_rlhha"):
                with self.subTest(mode=mode, method=method), tempfile.TemporaryDirectory() as directory:
                    result = subprocess.run(
                        [sys.executable, "-B", "-c", CLI_CHECK, str(ROOT), mode, method, directory],
                        cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                        capture_output=True, text=True, encoding="utf-8", timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
