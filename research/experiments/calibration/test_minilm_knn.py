from __future__ import annotations

import inspect
import json
import unittest
from pathlib import Path

import numpy as np

from .minilm_knn import (
    KNNConfig,
    deterministic_neighbors,
    normalized_neighbor_weights,
    observed_gains,
    predict_gains,
    select_strategy,
    validate_embeddings,
)
from .run_minilm_calibration import (
    C_RESULTS_ROOT,
    ENCODER_REVISION,
    FROZEN_ROOT,
    OUTPUT_ROOT,
    REPO_ROOT,
    RESULTS_ROOT,
    SHARED_EMBEDDING_ROOT,
    TARGET_MODEL_ID,
    load_and_validate_data,
    sha256,
)


def unit_vector(*pairs: tuple[int, float]) -> np.ndarray:
    value = np.zeros(384, dtype=np.float64)
    for index, coordinate in pairs:
        value[index] = coordinate
    return value / np.linalg.norm(value)


class KNNCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.query = unit_vector((0, 1.0))
        self.memory = np.stack([
            unit_vector((0, 0.8), (1, 0.6)),
            unit_vector((0, 0.8), (2, 0.6)),
            unit_vector((0, 0.6), (3, 0.8)),
        ])
        self.ids = ["b", "a", "c"]

    def test_neighbor_ties_are_deterministic_by_frozen_id(self) -> None:
        first_indices, first_distances = deterministic_neighbors(self.query, self.memory, self.ids, 3)
        second_indices, second_distances = deterministic_neighbors(self.query, self.memory, self.ids, 3)
        self.assertEqual([self.ids[index] for index in first_indices], ["a", "b", "c"])
        np.testing.assert_array_equal(first_indices, second_indices)
        np.testing.assert_allclose(first_distances, second_distances, atol=0, rtol=0)

    def test_weights_are_nonnegative_normalized_and_exact_match_safe(self) -> None:
        for weighting in ("uniform", "inverse_distance"):
            weights = normalized_neighbor_weights(np.asarray([0.2, 0.4, 0.8]), KNNConfig(3, weighting))
            self.assertTrue(np.all(weights >= 0))
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
        exact = normalized_neighbor_weights(np.asarray([0.0, 0.0, 0.3]), KNNConfig(3, "inverse_distance"))
        np.testing.assert_allclose(exact, [0.5, 0.5, 0.0], atol=0, rtol=0)

    def test_gain_calculation_preserves_negative_values(self) -> None:
        gain_b, gain_c = observed_gains(0.8, 0.2, 0.5)
        self.assertAlmostEqual(gain_b, -0.6)
        self.assertAlmostEqual(gain_c, -0.3)

    def test_exact_utility_ties_prefer_cheaper_strategy(self) -> None:
        self.assertEqual(select_strategy(0.0, 0.0), "A")
        self.assertEqual(select_strategy(0.2, 0.2), "B")

    def test_gain_regression_can_select_c_when_nearest_neighbor_prefers_a(self) -> None:
        query = unit_vector((0, 1.0))
        memory = np.stack([
            unit_vector((0, 0.999), (1, np.sqrt(1 - 0.999**2))),
            unit_vector((0, 0.9), (2, np.sqrt(1 - 0.9**2))),
            unit_vector((0, 0.8), (3, 0.6)),
        ])
        prediction = predict_gains(
            query,
            memory,
            ["nearest_prefers_A", "c1", "c2"],
            np.asarray([-0.2, 0.1, 0.1]),
            np.asarray([-0.1, 0.8, 0.8]),
            KNNConfig(3, "uniform"),
        )
        self.assertEqual(prediction.neighbor_ids[0], "nearest_prefers_A")
        self.assertEqual(prediction.selected_strategy, "C")
        self.assertGreater(prediction.predicted_gain_C, prediction.predicted_gain_B)

    def test_prediction_boundary_has_no_gold_or_test_outcome_arguments(self) -> None:
        names = set(inspect.signature(predict_gains).parameters)
        forbidden = {"answer", "gold", "f1", "em", "test_outcomes", "strategy_performance"}
        self.assertFalse(names & forbidden)

    def test_repeated_prediction_is_identical(self) -> None:
        args = (self.query, self.memory, self.ids, np.asarray([0.1, -0.2, 0.3]), np.asarray([0.2, 0.4, -0.1]), KNNConfig(3, "inverse_distance"))
        self.assertEqual(predict_gains(*args), predict_gains(*args))

    def test_embedding_validation_requires_384_finite_unit_dimensions(self) -> None:
        valid = np.stack([unit_vector((0, 1.0)), unit_vector((1, 1.0))])
        self.assertEqual(validate_embeddings(valid, expected_rows=2).shape, (2, 384))
        with self.assertRaises(ValueError):
            validate_embeddings(np.ones((2, 383)))
        invalid = valid.copy(); invalid[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_embeddings(invalid)


class FormalDataTests(unittest.TestCase):
    def test_frozen_counts_disjointness_model_and_complete_abc(self) -> None:
        manifests, records, _hashes = load_and_validate_data()
        self.assertEqual({key: len(value) for key, value in manifests.items()}, {"calibration": 50, "validation": 25, "test": 150})
        id_sets = {key: {row["question_id"] for row in value} for key, value in manifests.items()}
        self.assertFalse(id_sets["calibration"] & id_sets["validation"])
        self.assertFalse(id_sets["calibration"] & id_sets["test"])
        self.assertFalse(id_sets["validation"] & id_sets["test"])
        self.assertEqual(len(records), 225)
        for strategies in records.values():
            self.assertEqual(set(strategies), {"A", "B", "C"})
            self.assertEqual({row["resolved_model_id"] for row in strategies.values()}, {TARGET_MODEL_ID})

    def test_generated_embedding_and_prediction_artifacts_when_present(self) -> None:
        summary_path = OUTPUT_ROOT / "test_summary_metrics.json"
        if not summary_path.exists():
            self.skipTest("run the calibration CLI to create formal output artifacts")
        for split, expected in (("calibration", 50), ("validation", 25), ("test", 150)):
            values = np.load(SHARED_EMBEDDING_ROOT / f"{split}_embeddings.npy", allow_pickle=False)
            validate_embeddings(values, expected_rows=expected)
        predictions = [json.loads(line) for line in (OUTPUT_ROOT / "test_predictions.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual(len(predictions), 150)
        self.assertEqual(len({row["question_id"] for row in predictions}), 150)
        for row in predictions:
            weights = np.asarray(row["normalized_neighbor_weights"])
            self.assertTrue(np.all(weights >= 0))
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=10)
        metadata = json.loads((OUTPUT_ROOT / "calibration_memory_metadata.json").read_text())
        self.assertEqual(metadata["encoder"]["encoder_revision"], ENCODER_REVISION)
        self.assertEqual(metadata["source_sha256"]["ab_results"], sha256(RESULTS_ROOT / "outcome_metrics.jsonl"))
        self.assertEqual(metadata["source_sha256"]["c_results"], sha256(C_RESULTS_ROOT / "outcome_metrics.jsonl"))


if __name__ == "__main__":
    unittest.main()
