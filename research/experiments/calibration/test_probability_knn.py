from __future__ import annotations

import inspect
import unittest

import numpy as np

from .probability_knn import ProbabilityKNNConfig, distances, predict_probability_gains, validate_probabilities
from .run_t5_probability_calibration import load_silver_data
from .run_minilm_calibration import load_and_validate_data


class ProbabilityKNNTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = np.asarray([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        self.query = np.asarray([0.75, 0.15, 0.1])
        self.ids = ["b", "a", "c"]

    def test_probability_validation(self) -> None:
        validate_probabilities(self.memory, 3)
        with self.assertRaises(ValueError):
            validate_probabilities(np.ones((3, 3)))
        with self.assertRaises(ValueError):
            validate_probabilities(np.ones((2, 4)) / 4)

    def test_all_distances_are_finite_and_deterministic(self) -> None:
        for metric in ("euclidean", "cosine", "jensen_shannon"):
            first = distances(self.query, self.memory, metric)
            second = distances(self.query, self.memory, metric)
            self.assertTrue(np.isfinite(first).all())
            self.assertTrue((first >= 0).all())
            np.testing.assert_array_equal(first, second)

    def test_weights_and_neighbors_are_deterministic(self) -> None:
        for metric in ("euclidean", "cosine", "jensen_shannon"):
            for weighting in ("uniform", "inverse_distance"):
                config = ProbabilityKNNConfig(3, weighting, metric)
                first = predict_probability_gains(self.query, self.memory, self.ids, np.asarray([.1, -.2, .1]), np.asarray([-.1, .8, .8]), config)
                second = predict_probability_gains(self.query, self.memory, self.ids, np.asarray([.1, -.2, .1]), np.asarray([-.1, .8, .8]), config)
                self.assertEqual(first, second)
                self.assertTrue(all(x >= 0 for x in first.normalized_weights))
                self.assertAlmostEqual(sum(first.normalized_weights), 1.0, places=12)

    def test_weighted_gain_regression_not_neighbor_label_copy(self) -> None:
        prediction = predict_probability_gains(
            self.query, self.memory, ["nearest_prefers_A", "c1", "c2"],
            np.asarray([-0.2, 0.1, 0.1]), np.asarray([-0.1, 0.8, 0.8]),
            ProbabilityKNNConfig(3, "uniform", "euclidean"),
        )
        self.assertEqual(prediction.neighbor_ids[0], "nearest_prefers_A")
        self.assertEqual(prediction.selected_strategy, "C")

    def test_prediction_boundary_has_no_heldout_outcomes(self) -> None:
        names = set(inspect.signature(predict_probability_gains).parameters)
        self.assertFalse(names & {"answer", "gold", "test_f1", "test_outcomes", "em"})


class SilverDataTests(unittest.TestCase):
    def test_authentic_silver_counts_and_leakage_exclusion(self) -> None:
        manifests, _, _ = load_and_validate_data()
        train, valid, audit = load_silver_data(manifests)
        self.assertEqual(audit["released_hotpotqa_records"], 515)
        self.assertEqual(audit["excluded_frozen_records"], 123)
        self.assertEqual(audit["eligible_records"], 392)
        self.assertEqual((len(train), len(valid)), (313, 79))
        self.assertEqual(audit["frozen_overlap_after_exclusion_ids"], 0)
        self.assertFalse({r["id"] for r in train} & {r["id"] for r in valid})


if __name__ == "__main__":
    unittest.main()
