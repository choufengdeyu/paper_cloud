"""按论文公式交叉验证调度可行性、原始双目标及各算法统一评价。"""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import unittest

from gurobipy import GRB

from src.model import DEPOT, TerminalData, build_linear_z1_prime_z2_model, data_loader
from src.schedule_evaluator import ScheduleEvaluator


ROOT = Path(__file__).resolve().parents[1]


def small_data():
    """含直接换装、两个 AYC、同一 IT 连续运输及跨 AYC 安全等待的可手算算例。"""

    bays = list(range(1, 9))
    return TerminalData(
        I1=["u"], I2=["d"], I3=["l"], B=bays,
        K1=["AYC1", "AYC2"], K2=["AGV1", "AGV2"], K3=["IT1"],
        U1=["train"], U2=["ship"],
        D={("u", "ship"): 1, ("d", "ship"): 1, ("d", "train"): 1, ("l", "train"): 1},
        p_indirect_bay={("u", 1): 1, ("l", 6): 1},
        p_start_row={"u": 1, "d": 1, "l": 2}, p_end_row={"u": 2, "d": 2, "l": 1},
        A_start={"train": 0, "ship": 0}, A_end={"train": 10, "ship": 5},
        m_agv_to_bay={b: float(b) for b in bays},
        m_it_bay_to_track={b: 2.0 + b / 2 for b in bays},
        m_it_track_to_bay={b: 2.0 * b for b in bays},
        tau1=4, tau2=3, tau3=2, Gamma=2, d1=1, d2=1, v=1,
        M=10_000, w1=0.4, w2=0.3, w3=0.3,
        alpha1=0.1, alpha2=0.2, alpha3=0.3, alpha4=0.4, C1=0.5, C2=0.6, C3=0.7,
    )


class ModelEquationTests(unittest.TestCase):
    def setUp(self):
        self.data = small_data()
        self.position = [2, 3, 0.1, 0.2, 0.3]

    def test_original_z1_and_z2_match_formulas_not_linear_surrogate(self):
        value = ScheduleEvaluator(self.data).evaluate(self.position)
        self.assertTrue(value.plan["feasible"])
        plan = value.plan
        loads = [list(plan[key].values()) for key in ("ayc_empty_distance", "ayc_task_count", "ayc_makespan")]
        weights = (self.data.w1, self.data.w2, self.data.w3)
        expected_z1 = sum(weight * (min(load) / max(load) if max(load) else 1.0)
                          for weight, load in zip(weights, loads))
        surrogate = sum(weight * (max(load) - min(load)) for weight, load in zip(weights, loads))
        self.assertAlmostEqual(value.z1, expected_z1)
        self.assertNotAlmostEqual(value.z1, surrogate)
        self.assertEqual(plan["objective_1"], "z1_original")
        w = plan["waits"]
        expected_z2 = self.data.C1 * (
            self.data.alpha1 * w["ayc"] + self.data.alpha2 * (w["agv"] + w["agv_bay"])
            + self.data.alpha3 * (w["it"] + w["it_bay"])
            + self.data.alpha4 * sum(plan["ayc_empty_distance"].values())
        ) + self.data.C2 * plan["train_delay"] + self.data.C3 * plan["ship_delay"]
        self.assertAlmostEqual(value.z2, expected_z2)

    def test_it_return_trip_is_added_exactly_once(self):
        schedule = ScheduleEvaluator(self.data).evaluate(self.position).plan["schedule"]
        direct, loading = schedule[1], schedule[2]
        self.assertEqual(direct["it"]["vehicle"], loading["it"]["vehicle"])
        self.assertAlmostEqual(loading["it"]["h"], direct["it"]["finish"]
                               + self.data.m_it_track_to_bay[loading["bay"]])

    def test_safety_covers_waiting_before_lifting(self):
        schedule = ScheduleEvaluator(self.data).evaluate(self.position).plan["schedule"]
        checked = False
        for before, after in combinations(schedule, 2):
            distance = abs(before["bay"] - after["bay"])
            if before["ayc"] != after["ayc"] and distance <= self.data.Gamma:
                delta = (self.data.Gamma + 1 - distance) * self.data.d1 / (0.3 * self.data.v)
                self.assertGreaterEqual(after["start"] - after["wait1_max"] + 1e-9, before["finish"] + delta)
                checked = checked or after["wait1_max"] > 0
        self.assertTrue(checked)

    def delayed_train_data(self):
        return replace(self.data, I1=["u", "v"], I2=[],
                       D={("u", "ship"): 1, ("v", "ship"): 1, ("l", "train"): 1},
                       p_indirect_bay={("u", 1): 1, ("v", 8): 1, ("l", 1): 1},
                       p_start_row={"u": 1, "v": 1, "l": 2}, p_end_row={"u": 2, "v": 2, "l": 1},
                       A_start={"train": 1000, "ship": 0})

    def test_train_release_applies_to_a_later_ayc_task(self):
        data = self.delayed_train_data()
        value = ScheduleEvaluator(data).evaluate([2, 0.1, 0.2, 0.3])
        self.assertTrue(value.plan["feasible"])
        loading = value.plan["schedule"][-1]
        self.assertLess(loading["finish"], data.A_start["train"])
        self.assertGreaterEqual(loading["it"]["finish"] - data.tau2, data.A_start["train"])

    def test_bay_queues_use_agv_finish_and_it_start(self):
        agv_position = [2, 1, 0.1, 0.2, 0.3]
        schedule = ScheduleEvaluator(self.data).evaluate(agv_position).plan["schedule"]
        self.assertAlmostEqual(schedule[1]["agv"]["o"], schedule[0]["agv"]["finish"])
        self.assertGreater(schedule[1]["agv"]["o"], schedule[1]["agv"]["h"])
        self.check_fixed_plan(self.data, agv_position)
        data = replace(self.data, K3=["IT1", "IT2"])
        it_position = [2, 6, 0.1, 0.2, 0.3]
        schedule = ScheduleEvaluator(data).evaluate(it_position).plan["schedule"]
        direct, loading = schedule[1], schedule[2]
        self.assertNotEqual(direct["it"]["vehicle"], loading["it"]["vehicle"])
        self.assertAlmostEqual(loading["it"]["o"], direct["it"]["start"])
        self.assertLess(loading["it"]["o"], direct["it"]["finish"])
        self.check_fixed_plan(data, it_position)

    def test_horizon_and_invalid_inputs_are_not_marked_feasible(self):
        value = ScheduleEvaluator(replace(self.data, time_horizon=10)).evaluate(self.position)
        self.assertFalse(value.plan["feasible"])
        self.assertIn("周期", value.plan["reason"])
        for data in (replace(self.data, B=[1, 3]), replace(self.data, K3=[]), replace(self.data, w1=-0.1, w2=0.8)):
            with self.subTest(data=data), self.assertRaises(ValueError):
                ScheduleEvaluator(data)
            with self.assertRaises(ValueError):
                build_linear_z1_prime_z2_model(data)
        evaluator = ScheduleEvaluator(self.data)
        for invalid in ([2], [float("nan"), *self.position[1:]]):
            with self.assertRaises(ValueError):
                evaluator.evaluate(invalid)

    def check_fixed_plan(self, data, position):
        """固定同一调度的 x/delta/Y/z/y/s/f/h/o，检查模型可行并独立核对目标。"""

        value = ScheduleEvaluator(data).evaluate(position)
        self.assertTrue(value.plan["feasible"])
        model, variables = build_linear_z1_prime_z2_model(data)
        try:
            model.Params.OutputFlag = 0
            model.Params.Threads = 1
            model.Params.TimeLimit = 10
            model.Params.NonConvex = 0
            schedule = value.plan["schedule"]
            by_task = {item["task"]: item for item in schedule}
            allocations, times = set(), {}
            for item in schedule:
                task = item["task"]
                allocations.add((task, item["ayc"]))
                for key in ("s", "f"):
                    times[key, task, item["ayc"]] = item["start" if key == "s" else "finish"]
                for kind in ("agv", "it"):
                    vehicle = item[kind]
                    if vehicle:
                        equipment = vehicle["vehicle"]
                        allocations.add((task, equipment))
                        for key, field in (("s", "start"), ("f", "finish"), ("h", "h"), ("o", "o")):
                            times[key, task, equipment] = vehicle[field]
            arcs = set()
            for equipment in list(data.K1) + list(data.K2) + list(data.K3):
                path = [DEPOT] + [item["task"] for item in schedule if (item["task"], equipment) in allocations] + [DEPOT]
                arcs.update((before, after, equipment) for before, after in zip(path, path[1:]))
            variables["x"].LB = variables["x"].UB = value.plan["boundary"]
            for (task, bay), variable in variables["delta"].items():
                variable.LB = variable.UB = int(bay == by_task[task]["bay"])
            for key in ("Y", "z"):
                for pair, variable in variables[key].items():
                    variable.LB = variable.UB = int(pair in allocations)
            for arc, variable in variables["y"].items():
                variable.LB = variable.UB = int(arc in arcs)
            for key in ("s", "f", "h", "o"):
                for (task, equipment), variable in variables[key].items():
                    variable.LB = variable.UB = times.get((key, task, equipment), 0.0)
            model.setObjective(variables["z2"], GRB.MINIMIZE)
            model.optimize()
            self.assertEqual(model.Status, GRB.OPTIMAL)
            self.assertAlmostEqual(variables["z2"].getValue(), value.z2, places=6)
            extrema = [model.getVarByName(name).X for name in (
                "X1_max_empty_distance", "X2_min_empty_distance", "X3_max_task_count",
                "X4_min_task_count", "X5_max_makespan", "X6_min_makespan")]
            z1 = sum(weight * (extrema[index + 1] / extrema[index] if extrema[index] else 1.0)
                     for weight, index in zip((data.w1, data.w2, data.w3), (0, 2, 4)))
            self.assertAlmostEqual(z1, value.z1, places=8)
        finally:
            model.dispose()

    def test_improved_departures_satisfy_full_model_and_preserve_objective_values(self):
        from unittest.mock import patch
        from src.rlhha import RLHHA

        small = data_loader(ROOT / "data/instances/ins_01.json")
        position = [12.2, 5.1, 22.2, .1, .2, .3, .4, .5]
        cases = [(self.data, self.position), (small, position),
                 (replace(small, K2=small.K2[:2], K3=small.K3[:2]), position)]
        for data, position in cases:
            solver = RLHHA(data)
            extended = list(position) + [0.0] * (solver.dimension - len(position))
            refined = solver._evaluate_candidate(extended)
            # 固定全部主变量，检查新的 s/h/o、等待费用及安全约束。
            with patch.object(ScheduleEvaluator, "evaluate", return_value=refined):
                self.check_fixed_plan(data, position)

    def test_nonzero_rlhha_vehicle_ranks_satisfy_full_model(self):
        from unittest.mock import patch
        from src.rlhha import RLHHA

        small = data_loader(ROOT / "data/instances/ins_01.json")
        data = replace(small, K2=small.K2[:2], K3=small.K3[:2])
        position = [12.2, 5.1, 22.2, .1, .2, .3, .4, .5]
        solver = RLHHA(data)
        extended = position + [1.0] * (solver.dimension - len(position))
        refined = solver._evaluate_candidate(extended)
        with patch.object(ScheduleEvaluator, "evaluate", return_value=refined):
            self.check_fixed_plan(data, position)

    def test_fixed_heuristic_plans_satisfy_gurobi_and_share_objective_values(self):
        self.check_fixed_plan(self.data, self.position)
        self.check_fixed_plan(self.delayed_train_data(), [2, 0.1, 0.2, 0.3])
        self.check_fixed_plan(data_loader(ROOT / "data/instances/ins_01.json"),
                              [12, 5, 22, 0.1, 0.2, 0.3, 0.4, 0.5])

    def test_every_heuristic_uses_the_same_original_nonlinear_objectives(self):
        from src.cpt_qlmopso import CPTQLMOPSO
        from src.rlhha import RLHHA
        from src.moead import MOEAD
        from src.mopso import MOPSO
        from src.nsga2 import NSGA2
        from src.rlhha import RLHHA

        expected = ScheduleEvaluator(self.data).evaluate(self.position)
        for cls in (CPTQLMOPSO, RLHHA, MOEAD, MOPSO, NSGA2, RLHHA):
            with self.subTest(algorithm=cls.__name__):
                solver = cls(self.data, seed=19)
                position = list(self.position)
                if isinstance(solver, RLHHA):
                    position += [0.0] * (solver.dimension - len(position))
                value = solver._evaluate(position)
                self.assertEqual((value.z1, value.z2, value.plan), (expected.z1, expected.z2, expected.plan))


if __name__ == "__main__":
    unittest.main()
