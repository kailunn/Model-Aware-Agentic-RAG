from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from demo.demo_backend import (
    MODEL_LABELS,
    cached_outcomes,
    match_test_question,
    normalize_question_text,
    route,
    safe_questions,
    saved_prediction,
    test_questions,
    validate_artifacts,
)


class DemoBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.questions = test_questions()

    def test_artifact_readiness_and_split_safety(self) -> None:
        status = validate_artifacts()
        self.assertEqual(status["test_questions"], 150)
        self.assertEqual(status["calibration_questions"], 50)
        self.assertTrue(set(safe_questions()["calibration"]).isdisjoint(safe_questions()["test"]))

    def test_cached_abc_outcomes_are_complete(self) -> None:
        for model in MODEL_LABELS:
            rows = cached_outcomes(model)
            self.assertEqual(len(rows), 450)
            for question in self.questions:
                self.assertEqual({s for q, s in rows if q == question["question_id"]}, set("ABC"))

    def test_all_test_questions_match_by_normalized_exact_text(self) -> None:
        for question in self.questions:
            matched = match_test_question(f"  \n{question['question_text']}  \t")
            self.assertIsNotNone(matched)
            self.assertEqual(matched["question_id"], question["question_id"])
        self.assertEqual(len({normalize_question_text(q["question_text"]) for q in self.questions}), 150)

    def test_unknown_question_is_not_substituted(self) -> None:
        self.assertIsNone(match_test_question("Who invented a fictional demo answer?"))

    def test_recording_examples_match_and_retrieve_cached_results(self) -> None:
        q2 = match_test_question("What is the name of the daughter of the Irish entertainer in the girl band Maxi, Dick and Twink?")
        q3 = match_test_question("What movie was released at a later date, My Dog Tulip or Monsters vs. Aliens?")
        self.assertEqual(q2["question_id"], "5a722fae55429971e9dc9343")
        self.assertEqual(route("gemma12b", "minilm_knn", q2["question_id"]).selected_strategy, "B")
        self.assertEqual(route("gemma12b", "t5_knn", q2["question_id"]).selected_strategy, "C")
        self.assertEqual(q3["question_id"], "5a7299e75542991f9a20c524")
        self.assertEqual(route("gemma12b", "t5_knn", q3["question_id"]).selected_strategy, "C")
        q3_31 = route("gemma31b", "t5_knn", q3["question_id"])
        self.assertEqual(q3_31.selected_strategy, "A")
        self.assertNotIn("generated_answer", q3_31.cached_record)
        self.assertEqual(q3_31.cached_record["f1"], 1.0)
        self.assertEqual(q3_31.cached_record["retrieval_calls"], 0)

    def test_routing_still_works_when_metric_artifacts_are_unavailable(self) -> None:
        qid = self.questions[2]["question_id"]
        with patch("demo.demo_backend.cached_outcomes", return_value=None):
            result = route("gemma31b", "t5_knn", qid)
        self.assertEqual(result.selected_strategy, "A")
        self.assertIsNone(result.cached_record)

    def test_all_knn_routes_match_saved_validated_predictions(self) -> None:
        for model in MODEL_LABELS:
            for method in ("minilm_knn", "t5_knn"):
                for question in self.questions:
                    qid = question["question_id"]
                    self.assertEqual(route(model, method, qid).selected_strategy, saved_prediction(model, method, qid))

    def test_t5_direct_is_shared_and_matches_saved_predictions(self) -> None:
        for question in self.questions:
            qid = question["question_id"]
            result12 = route("gemma12b", "t5_direct", qid)
            result31 = route("gemma31b", "t5_direct", qid)
            self.assertEqual(result12.selected_strategy, result31.selected_strategy)
            self.assertTrue(np.array_equal(result12.representation, result31.representation))
            self.assertEqual(result12.selected_strategy, saved_prediction("gemma12b", "t5_direct", qid))
            self.assertEqual(result31.selected_strategy, saved_prediction("gemma31b", "t5_direct", qid))

    def test_route_uses_cached_metrics_without_redistributing_answer_text(self) -> None:
        qid = self.questions[0]["question_id"]
        for model in MODEL_LABELS:
            for method in ("minilm_knn", "t5_knn", "t5_direct", "always_a", "always_b", "always_c"):
                result = route(model, method, qid)
                self.assertEqual(result.cached_record["question_id"], qid)
                self.assertEqual(result.cached_record["strategy"], result.selected_strategy)
                self.assertNotIn("generated_answer", result.cached_record)
                self.assertIn("f1", result.cached_record)
                self.assertIn("exact_match", result.cached_record)


if __name__ == "__main__":
    unittest.main()
