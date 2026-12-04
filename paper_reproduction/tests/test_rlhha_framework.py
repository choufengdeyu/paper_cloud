"""验证码头个体选择、八种算子、档案 HV/SP 奖励及 Q 更新。"""

from copy import deepcopy
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from src.rlhha import RLHHA
from src.model import data_loader
from src.rlhha import RLHHA
from src.schedule_evaluator import Evaluation


ROOT = Path(__file__).resolve().parents[1]
SOLVERS = (RLHHA,)


def point(z1, z2, feasible=True, position=None):
    return Evaluation([] if position is None else list(position), z1, z2, {"feasible": feasible})


class RLHHAFrameworkTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")

    def test_archive_metrics_and_compromise_by_hand(self):
        archive = [point(1, 3), point(0.75, 1), point(0, 0)]
        for cls in SOLVERS:
            controller = cls(self.data).controller
            # 固定尺度 1 时，三个点变为 (0,.75)、(.25,.5)、(1,0)。
            hv, sp = controller.metrics(archive, 1)
            self.assertAlmostEqual(hv, 1.1*.35 + .85*.25 + .1*.5)
            self.assertAlmostEqual(sp, .75/math.sqrt(3))
            self.assertEqual(controller.compromise(archive), 1)
            self.assertEqual(controller.metrics([], 1), (0, None))
            _, one_sp = controller.metrics(archive[:1], 1)
            row = controller.update(0, 0, (0, one_sp), (hv, sp), .2, .8,
                                    stagnation=0, use_spacing=False)
            self.assertAlmostEqual(row["reward"], math.tanh(hv / .0121))
            self.assertEqual(row["sp_improvement"], 0)

    def test_uniform_parent_choice_excludes_infeasible_individuals(self):
        for cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__):
                solver = cls(self.data, population_size=5, generations=0, seed=19)
                position = [12.0, 5.0, 22.0, 0.1, 0.2, 0.3, 0.4, 0.5]
                valid = [point(0.2, 8, position=position), point(0.5, 5, position=position),
                         point(0.8, 2, position=position)]
                invalid = point(1.0, 0, False, position)
                original = deepcopy(valid + [invalid])
                parents, children = solver._apply_action(4, valid + [invalid])
                self.assertTrue(all(parent is not invalid for parent in parents))
                self.assertEqual(len(parents), len(children))
                self.assertEqual(len(parents), 5)
                self.assertEqual(valid + [invalid], original)
                # 一对内不重复父代；只有一个可行候选时允许自交以继续搜索。
                for offset in (0, 2):
                    self.assertIsNot(parents[offset], parents[offset + 1])
                parents, children = solver._apply_action(4, [invalid, valid[0]])
                self.assertTrue(all(parent is valid[0] for parent in parents))
                self.assertEqual(len(children), 5)

    def test_survivors_keep_diverse_pareto_extremes_without_truncating_archive(self):
        front = [point(0.95, 90), point(0.8, 30), point(0.5, 10), point(0.2, 2), point(0.1, 1)]
        dominated, invalid = point(0.05, 100), point(1, 0, False)
        for cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__):
                solver = cls(self.data, population_size=2, generations=0, seed=19)
                candidates = front + [dominated, invalid]
                valid = front + [dominated]
                original = deepcopy(candidates)
                survivors = solver._refresh(candidates)
                self.assertIn(front[0], survivors)
                self.assertIn(front[-1], survivors)
                self.assertEqual(len(survivors), 2)
                self.assertTrue(all(item in front for item in survivors))
                self.assertIsNot(survivors[0], survivors[1])
                self.assertEqual(solver._archive(candidates), front)
                self.assertEqual(candidates, original)

    def test_refresh_keeps_front_before_fillers_and_never_reintroduces_penalties(self):
        best, filler = point(0.9, 1), point(0.1, 9)
        invalid = point(1.0, 0, False)
        for cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__):
                solver = cls(self.data, population_size=5, generations=0, seed=19)
                survivors = solver._refresh([filler, invalid, best])
                self.assertEqual(len(survivors), 5)
                self.assertIs(survivors[0], best)
                self.assertTrue(all(item.plan["feasible"] for item in survivors))
                self.assertIn(filler, survivors)
                self.assertEqual(solver._refresh([invalid]), [invalid] * 5)
                with self.assertRaises(ValueError):
                    solver._refresh([])

    def test_repeated_candidates_do_not_change_selection_frame_or_random_search(self):
        candidates = [point(0.9, 9), point(0.7, 5), point(0.5, 2)]
        for cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__):
                first = cls(self.data, population_size=2, generations=0, seed=19)
                second = cls(self.data, population_size=2, generations=0, seed=19)
                actual = second._refresh(candidates + deepcopy(candidates) + candidates)
                self.assertEqual(first._refresh(candidates), actual)

    def test_q_update_uses_old_state_action_and_actual_next_state(self):
        parents = [point(0.2, 8), point(0.4, 6)]
        children = [point(0.6, 4), point(0.8, 2)]
        for cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__):
                solver = cls(self.data, population_size=2, generations=2, seed=19)
                solver.epsilon = 0
                solver.q_table[:] = [[-2.0] * 8 for _ in range(6)]
                solver.q_table[0][3], solver.q_table[2][5] = 4.0, 3.0
                with patch.object(solver, "_evaluate", side_effect=parents), patch.object(
                    solver, "_apply_action", side_effect=[(parents, children), (children, parents)]
                ):
                    outcome = solver.solve()
                first, second = outcome["history"]
                self.assertEqual((first["state"], first["action"], first["next_state"]), (0, 3, 0))
                self.assertEqual((second["state"], second["action"], second["next_state"]), (0, 3, 2))
                expected_first = 4 + solver.alpha * (first["reward"] + solver.gamma * 4 - 4)
                expected_second = expected_first + solver.alpha * (solver.gamma * 3 - expected_first)
                self.assertEqual(first["q_before"], 4.0)
                self.assertAlmostEqual(second["q_before"], expected_first)
                self.assertAlmostEqual(first["q_after"], expected_first)
                self.assertAlmostEqual(second["q_after"], expected_second)
                self.assertAlmostEqual(solver.q_table[0][3], expected_second)
                self.assertEqual(solver.q_table[2][5], 3.0)

    def test_population_selection_does_not_remove_discovered_pareto_points(self):
        initial = [point(0.9, 9), point(0.3, 1)]
        children = [point(0.8, 6), point(0.5, 2)]
        for cls in SOLVERS:
            with self.subTest(algorithm=cls.__name__):
                solver = cls(self.data, population_size=2, generations=1, seed=19)
                with patch.object(solver, "_evaluate", side_effect=initial), patch.object(
                    solver, "_apply_action", return_value=(initial, children)
                ):
                    outcome = solver.solve()
                self.assertEqual(len(outcome["pareto_front"]), 4)
                self.assertIn(outcome["selected"], outcome["pareto_front"])



if __name__ == "__main__":
    unittest.main()
