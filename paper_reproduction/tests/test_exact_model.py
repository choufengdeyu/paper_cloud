"""验证秒制时间、两个模型的隔离和条件约束；需要可用的 Gurobi 许可证。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gurobipy import GRB

from src.exact_solver import _stage_summary, solve_instance
from src.result_io import GROUPED_EXACT_RESULT_COLUMNS as EXACT_RESULT_COLUMNS, format_csv_number, read_table
from src.model import (
    DEPOT, TerminalData, build_linear_z1_prime_z2_model,
    build_original_z1_model, data_loader,
)


ROOT = Path(__file__).resolve().parents[1]


class ExactModelTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def configure(self, model):
        self.addCleanup(model.dispose)
        model.Params.OutputFlag = 0
        model.Params.Threads = 2
        model.Params.TimeLimit = 15
        model.Params.NumericFocus = 2

    def test_default_limits_none_fallback_and_explicit_overrides_apply_to_every_stage(self):
        cases = (
            ({}, 3600, 0.01),
            ({"time_limit": None, "mip_gap": None}, 3600, 0.01),
            ({"time_limit": 120, "mip_gap": 0.001}, 120, 0.001),
            ({"time_limit": 300}, 300, 0.01),
            ({"mip_gap": 0.05}, 3600, 0.05),
            ({"time_limit": None, "mip_gap": 0}, 3600, 0),
        )
        for kwargs, expected_time, expected_gap in cases:
            # 不执行真实优化，直接检查三个独立模型在 optimize 前获得的参数。
            models = [SimpleNamespace(Params=SimpleNamespace(), NumQConstrs=count, NumQNZs=0, SolCount=0,
                                      update=Mock(), setObjective=Mock(), optimize=Mock(), dispose=Mock())
                      for count in (3, 0, 0)]
            with self.subTest(kwargs=kwargs), TemporaryDirectory() as directory, patch.multiple(
                "src.exact_solver",
                build_original_z1_model=Mock(return_value=(models[0], {"z1_original": None})),
                build_linear_z1_prime_z2_model=Mock(side_effect=[
                    (models[1], {"z1_prime": None}), (models[2], {"z2": None})]),
                _stage_summary=Mock(side_effect=lambda model, value: {
                    "status": "TIME_LIMIT", "runtime_seconds": 0, "objective_value": None}),
                extract_solution=Mock(return_value={"status": "TIME_LIMIT"}),
                save_run=Mock(side_effect=lambda result, *args: result),
            ):
                solve_instance(1, self.data, Path(directory) / "limits.log", Path(directory) / "limits.csv",
                               threads=2, show_console=False, **kwargs)
            for model in models:
                self.assertEqual(model.Params.TimeLimit, expected_time)
                self.assertEqual(model.Params.MIPGap, expected_gap)
                model.optimize.assert_called_once_with()
                model.dispose.assert_called_once_with()

    def test_model_isolation_and_bounds(self):
        # 两种构建方式使用同一份秒制数据，不能修改启发式算法共享的输入。
        for original, builder in (
            (True, build_original_z1_model),
            (False, build_linear_z1_prime_z2_model),
        ):
            with self.subTest(original=original):
                model, variables = builder(self.data)
                self.configure(model)
                model.update()
                self.assertEqual(model.NumQConstrs, 3 if original else 0)
                self.assertEqual(model.NumQNZs, 0)
                self.assertEqual("z1_original" in variables, original)
                self.assertEqual(model.getVarByName("z1_count_ratio") is not None, original)
                self.assertLessEqual(model.MaxCoeff, 338.0)
                self.assertEqual(variables["time_unit_seconds"], 1.0)
                self.assertEqual(variables["time_horizon_seconds"], self.data.M)
                self.assertTrue(all(var.UB < GRB.INFINITY for var in model.getVars()))
                for key in ("s", "f", "h", "o", "W1", "W2", "ayc_arrival"):
                    self.assertTrue(all(var.UB == self.data.M for var in variables[key].values()))
        self.assertEqual(self.data.tau1, 140)
        self.assertEqual(self.data.v, 2)

    def test_three_stages_and_known_objectives(self):
        solved_models = []

        def checked_summary(model, objective_value):
            self.assertIsNone(model.getConstrByName("fix_z1_prime_for_z2"))
            solved_models.append((model, model.ModelSense))
            return _stage_summary(model, objective_value)

        # 保存到临时目录，不覆盖用户已有实验结果。
        with TemporaryDirectory() as directory, patch("src.exact_solver._stage_summary", side_effect=checked_summary):
            result = solve_instance(
                1, self.data, Path(directory) / "check.log", Path(directory) / "check.csv",
                time_limit=5, threads=2, show_console=False,
            )
            self.assertEqual(result["seed"], 2026)
            saved = read_table(Path(result["solution_path"]))[0]
            self.assertEqual(list(saved), EXACT_RESULT_COLUMNS)
            prime_stage = result["stages"]["z1_prime"]
            if prime_stage["status"] == "OPTIMAL":
                self.assertEqual(saved["Z1_PRIME"], str(format_csv_number(prime_stage["objective_value"])))
            else:
                self.assertEqual(saved["Z1_PRIME"], "NA")
            for stage in result["stages"].values():
                self.assertRegex(Path(stage["log_file"]).read_text(encoding="utf-8"), r"Seed\s+2026")
        self.assertAlmostEqual(result["stages"]["z1_original"]["objective_value"], 0.9, places=5)
        self.assertAlmostEqual(result["stages"]["z1_prime"]["objective_value"], 0.3, places=5)
        self.assertEqual([stage["quadratic_constraints"] for stage in result["stages"].values()], [3, 0, 0])
        self.assertEqual(result["optimization_method"], "independent_z1_z1_prime_z2")
        self.assertEqual([sense for _, sense in solved_models], [GRB.MAXIMIZE, GRB.MINIMIZE, GRB.MINIMIZE])
        self.assertEqual(len({id(model) for model, _ in solved_models}), 3)
        self.assertNotIn("z1_prime_fixing_tolerance", result)
        self.assertTrue(all(stage.get("solution_reliable") for stage in result["stages"].values()))

    def test_cost_and_z1_prime_keep_second_based_values(self):
        # 设置提前离港，验证等待和延误直接使用秒制时间计算成本。
        data = replace(self.data, time_horizon=10_000, A_end={u: 0 for u in self.data.U1 + self.data.U2})
        model, variables = build_linear_z1_prime_z2_model(data)
        self.configure(model)
        model.Params.NonConvex = 0
        model.setObjective(variables["z2"], GRB.MINIMIZE)
        model.optimize()
        self.assertGreater(model.SolCount, 0)
        self.assertEqual(variables["time_horizon_seconds"], 10_000)
        self.assertTrue(all(var.UB == 10_000 for var in variables["s"].values()))
        w1 = sum(var.X for var in variables["W1"].values())
        w2 = {
            k: sum(var.X for (i, vehicle, ayc), var in variables["W2"].items() if vehicle == k)
            for k in data.K2 + data.K3
        }
        occupied = {k: sum(var.X for (i, vehicle), var in variables["vehicle_bay_wait"].items() if vehicle == k) for k in w2}
        distance = sum(var.X for (i, j, k), var in variables["E"].items() if i != DEPOT and j != DEPOT)
        expected = data.C1 * (
            data.alpha1 * w1
            + data.alpha2 * sum(w2[k] + occupied[k] for k in data.K2)
            + data.alpha3 * sum(w2[k] + occupied[k] for k in data.K3)
            + data.alpha4 * distance
        ) + data.C2 * sum(var.X for var in variables["train_delay"].values()) + data.C3 * sum(var.X for var in variables["ship_delay"].values())
        self.assertAlmostEqual(variables["z2"].getValue(), expected, places=6)
        x = [model.getVarByName(name).X for name in (
            "X1_max_empty_distance", "X2_min_empty_distance", "X3_max_task_count",
            "X4_min_task_count", "X5_max_makespan", "X6_min_makespan",
        )]
        self.assertAlmostEqual(variables["z1_prime"].getValue(), data.w1 * (x[0] - x[1]) + data.w2 * (x[2] - x[3]) + data.w3 * (x[4] - x[5]), places=6)

    def test_safety_boundary_and_zero_distance(self):
        data = TerminalData(
            I1=["a", "b"], I2=[], I3=[], B=list(range(1, 11)),
            K1=["AYC1", "AYC2"], K2=["AGV1"], K3=[], U1=[], U2=["S1"],
            D={("a", "S1"): 1, ("b", "S1"): 1},
            p_indirect_bay={("a", 4): 1, ("b", 7): 1},
            m_agv_to_bay={b: 1.0 for b in range(1, 11)}, Gamma=3,
            d1=13, time_horizon=1000,
        )
        model, variables = build_original_z1_model(data)
        self.configure(model)
        model.Params.NonConvex = 2
        model.optimize()
        self.assertGreater(model.SolCount, 0)
        # 距离恰等于 Gamma 时，安全约束必须激活，而不是被 1e-6 容差绕过。
        self.assertAlmostEqual(model.getVarByName("safety_close[a,b]").X, 1)
        self.assertAlmostEqual(model.getVarByName("Delta_safe[a,b]").X, 13 / 0.3)
        self.assertAlmostEqual(model.getVarByName("X1_max_empty_distance").X, 0)
        self.assertAlmostEqual(model.getVarByName("z1_distance_ratio").X, 1)

    def test_quality_failure_is_not_reported_as_optimal(self):
        model = SimpleNamespace(
            Status=GRB.OPTIMAL, SolCount=1, Runtime=0, ObjBound=1, MIPGap=0,
            MaxVio=5.2, ConstrVio=5.2, BoundVio=0, IntVio=0, NumQConstrs=0,
            Params=SimpleNamespace(FeasibilityTol=1e-6, IntFeasTol=1e-5), message=lambda text: None,
        )
        summary = _stage_summary(model, 1)
        self.assertEqual(summary["status"], "NUMERICAL_VIOLATION")
        self.assertIsNone(summary["objective_value"])


if __name__ == "__main__":
    unittest.main()
