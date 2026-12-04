"""验证恢复的二维 HV、固定参考点、独立评价与旧配置的无损加载。"""

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from src.indicators import (
    default_config, evaluate_front, hypervolume, load_or_create_config, validate_config,
)
from src.model import data_loader


ROOT = Path(__file__).resolve().parents[1]


def point(z1, z2):
    return SimpleNamespace(z1=z1, z2=z2, plan={"feasible": True})


class HypervolumeTests(unittest.TestCase):
    def setUp(self):
        self.data = data_loader(ROOT / "data/instances/ins_01.json")
        self.values = [point(0.9, 5), point(0.8, 3), point(0.5, 2)]

    def config(self):
        config = default_config(1, self.data)
        config["hv"].update(source="manual_fixed_bounds", lower=[0.0, 0.0], upper=[1.0, 10.0])
        return config

    def test_area_is_union_not_sum_of_overlapping_rectangles(self):
        self.assertEqual(hypervolume([(1, 4), (3, 2)], (5, 6)), 12)
        self.assertEqual(hypervolume([(1, 4), (3, 2), (1, 4), (4, 5)], (5, 6)), 12)
        self.assertEqual(hypervolume([], (5, 6)), 0)
        self.assertEqual(hypervolume([(5, 6)], (5, 6)), 0)

    def test_reference_and_points_are_validated(self):
        for points, reference in (([(6, 2)], (5, 6)), ([(math.nan, 1)], (5, 6)),
                                  ([(1, math.inf)], (5, 6)), ([], (math.inf, 6))):
            with self.subTest(points=points, reference=reference), self.assertRaises(ValueError):
                hypervolume(points, reference)

    def test_normalized_hv_matches_hand_calculation_without_gd_ideal(self):
        config = self.config()
        original, original_values = deepcopy(config), deepcopy(self.values)
        metrics, _ = evaluate_front(self.values, config)
        self.assertAlmostEqual(metrics["HV"], 0.84)
        self.assertIsNone(metrics["GD"])
        self.assertIsNotNone(metrics["SP"])
        self.assertEqual(config, original)
        self.assertEqual(self.values, original_values)

    def test_hv_is_independent_of_sp_scale_and_gd_ideal(self):
        config = self.config()
        first = evaluate_front(self.values, config)[0]["HV"]
        config.update(scale=20.0, calibrated=True, source="frozen_pilot_fronts",
                      ideal=[1.0, 0.0], ideal_source="manual")
        self.assertEqual(evaluate_front(self.values, config)[0]["HV"], first)
        config["ideal"] = [0.85, 1.0]
        self.assertEqual(evaluate_front(self.values, config)[0]["HV"], first)

    def test_empty_and_single_point_fronts_have_defined_hv(self):
        config = self.config()
        self.assertEqual(evaluate_front([], config)[0]["HV"], 0)
        metrics, _ = evaluate_front(self.values[:1], config)
        self.assertAlmostEqual(metrics["HV"], 0.6)
        self.assertIsNone(metrics["SP"])
        self.assertIsNone(metrics["GD"])

    def test_out_of_reference_does_not_disable_other_metrics_or_change_frame(self):
        config = self.config()
        before = deepcopy(config)
        metrics, _ = evaluate_front([point(0.9, 12), point(0.8, 3)], config)
        self.assertIsNone(metrics["HV"])
        self.assertEqual(metrics["SP"], 0)
        self.assertIn("HV_REFERENCE_OUT_OF_RANGE", metrics["metric_status"])
        self.assertEqual(config, before)

    def test_old_sp_gd_config_is_augmented_only_in_memory(self):
        config = self.config()
        config.pop("hv")
        config["metrics"] = ["SP", "GD"]
        config.update(scale=10.0, calibrated=True, source="frozen_pilot_fronts",
                      ideal=[1.0, 0.0], ideal_source="manual")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ins_01.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            before = path.read_bytes()
            loaded = load_or_create_config(path, 1, self.data)
            self.assertEqual(loaded["metrics"], ["SP", "GD", "HV"])
            self.assertEqual(loaded["scale"], 10.0)
            self.assertEqual(loaded["ideal"], [1.0, 0.0])
            self.assertEqual(loaded["hv"]["reference_point"], [1.1, 1.1])
            self.assertEqual(path.read_bytes(), before)
            metrics = evaluate_front(self.values, loaded)[0]
            self.assertIsNone(metrics["HV"])
            self.assertIn("HV_PILOT_REQUIRED", metrics["metric_status"])

    def test_default_frame_is_shared_and_invalid_hv_config_is_rejected(self):
        first = default_config(1, self.data)["hv"]
        other = default_config(1, replace(self.data, time_limit=5, mip_gap=0.5))["hv"]
        self.assertEqual(first, other)
        self.assertIsNone(first["lower"])
        self.assertIsNone(first["upper"])
        self.assertEqual(first["source"], "pending_pilot")
        self.assertEqual(first, default_config(1, replace(self.data, M=100))["hv"])
        self.assertEqual(first["reference_point"], [1.1, 1.1])
        for changes in ({"reference_point": [1, 1.1]}, {"upper": [1, 0]},
                        {"lower": [math.nan, 0]}, {"objective_transform": ["-Z1", "Z2"]},
                        {"lower": [-0.9, 0]}, {"upper": [0.9, 10]}):
            config = self.config()
            config["hv"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config(config, 1, self.data)

    def test_legacy_two_axis_frame_migrates_only_hv_and_keeps_cost_bounds(self):
        config = self.config()
        config.update(calibrated=True, source="frozen_pilot_fronts", scale=10.0,
                      ideal=[1.0, 0.0], ideal_source="manual")
        config["hv"] = {"source": "frozen_pooled_front_extremes", "objective_transform": ["-Z1", "Z2"],
                        "lower": [-0.9, 2.0], "upper": [-0.5, 5.0], "reference_point": [1.01, 1.01],
                        "degenerate_axes": [0]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ins_01.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            original = path.read_bytes()
            loaded = load_or_create_config(path, 1, self.data)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(loaded["hv"]["objective_transform"], ["1-Z1", "Z2"])
            self.assertEqual(loaded["hv"]["normalization"], "z2_minmax")
            self.assertEqual(loaded["hv"]["lower"], [0.0, 2.0])
            self.assertEqual(loaded["hv"]["upper"], [1.0, 5.0])
            self.assertEqual(loaded["hv"]["reference_point"], [1.1, 1.1])
            self.assertEqual(loaded["hv"]["degenerate_axes"], [])
            self.assertEqual({key: value for key, value in loaded.items() if key != "hv"},
                             {key: value for key, value in config.items() if key != "hv"})
            self.assertAlmostEqual(evaluate_front(self.values, loaded)[0]["HV"], 0.9)


if __name__ == "__main__":
    unittest.main()
