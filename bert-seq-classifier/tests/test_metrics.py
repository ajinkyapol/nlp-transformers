"""Deterministic, model-free tests for calibration and evaluation."""

import json
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from bert_seq_classifier.calibration import calibrate
from bert_seq_classifier.evaluation import evaluate


class CalibrationTests(unittest.TestCase):
    def test_objective_ties_and_threshold_inclusion(self):
        probabilities = np.array([[0.90], [0.45], [0.50]])
        targets = np.array([[1], [1], [0]])
        groups = ["p1", "p2", "n1"]
        for task in ("listing_type", "listing_status", "amenities"):
            with self.subTest(task=task):
                result = calibrate(probabilities, targets, groups, ["a"], task, min_groups=1)
                self.assertEqual(result["global_threshold"], 0.30)
                self.assertEqual(result["thresholds"]["a"], 0.30 if task == "amenities" else 0.51)
                self.assertEqual(result["fallback_reasons"]["a"], None)
                self.assertEqual(result["grid"], [i / 100 for i in range(30, 80)])
                self.assertEqual(result["tie_break"], "lowest_threshold")
                self.assertEqual(result["comparison"], ">=")
                json.dumps(result, allow_nan=False)

    def test_default_support_boundary_mixed_groups_and_fallback(self):
        # A mixed group contributes only to positive groups, despite negative rows.
        groups = [f"p{i}" for i in range(20)] + ["p0"] + [f"n{i}" for i in range(20)]
        targets = np.array([[1, 0]] * 20 + [[0, 0]] + [[0, 0]] * 20)
        probabilities = np.array([[0.8, 0.1]] * 20 + [[0.2, 0.1]] + [[0.2, 0.1]] * 20)
        result = calibrate(probabilities, targets, groups, ["common", "rare"], "amenities")
        self.assertEqual(result["support"]["common"], {
            "positive_groups": 20, "negative_groups": 20,
            "positive_rows": 20, "negative_rows": 21,
        })
        self.assertIsNone(result["fallback_reasons"]["common"])
        self.assertEqual(result["support"]["rare"]["positive_groups"], 0)
        self.assertEqual(result["thresholds"]["rare"], result["global_threshold"])
        self.assertIn("positive_groups", result["fallback_reasons"]["rare"])
        result = calibrate(probabilities[:-1], targets[:-1], groups[:-1],
                           ["common", "rare"], "amenities")
        self.assertIn("negative_groups", result["fallback_reasons"]["common"])

    def test_no_positives_and_grid_upper_endpoint(self):
        result = calibrate([[0.2], [0.8]], [[0], [0]], ["a", "b"], ["x"], "amenities")
        self.assertEqual(result["global_score"], 0.0)
        self.assertEqual(result["global_threshold"], 0.30)
        result = calibrate([[0.79], [0.78]], [[1], [0]], ["a", "b"], ["x"],
                           "amenities", min_groups=1)
        self.assertEqual(result["global_threshold"], 0.79)
        self.assertEqual(result["thresholds"]["x"], 0.79)

    def test_invalid_inputs(self):
        cases = [
            ([[0.2]], [[1, 0]], ["g"], ["x"], "amenities", 1),
            ([0.2], [1], ["g"], ["x"], "amenities", 1),
            ([[float("nan")]], [[1]], ["g"], ["x"], "amenities", 1),
            ([[0.2]], [[float("inf")]], ["g"], ["x"], "amenities", 1),
            ([[1.1]], [[1]], ["g"], ["x"], "amenities", 1),
            ([[0.2]], [[0.5]], ["g"], ["x"], "amenities", 1),
            ([[0.2]], [[1]], [], ["x"], "amenities", 1),
            ([[0.2]], [[1]], [""], ["x"], "amenities", 1),
            ([[0.2]], [[1]], ["g"], ["x"], "other", 1),
            ([[0.2]], [[1]], ["g"], ["x"], "amenities", 0),
            ([[0.2, 0.3]], [[1, 0]], ["g"], ["x", "x"], "amenities", 1),
            (np.empty((0, 1)), np.empty((0, 1)), [], ["x"], "amenities", 1),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                calibrate(*args)


class EvaluationTests(unittest.TestCase):
    def test_aggregate_per_label_empty_and_slices(self):
        probabilities = np.array([[0.9, 0.6], [0.1, 0.1], [0.8, 0.1], [0.1, 0.1]])
        targets = np.array([[1, 0], [0, 0], [0, 1], [1, 0]])
        labels = ["a", "b"]
        records = [
            {"edge_case": "negation", "domain": "real_estate", "template_family": "location_only",
             "semantic_group_id": "g1", "ner_error": True, "ner_error_flags": {"partial": True}},
            {"edge_case": None, "domain": "real_estate", "template_family": "location_only",
             "semantic_group_id": "g1", "ner_error": False, "ner_error_flags": {"partial": False}},
            {"edge_case": "negation", "domain": "other", "template_family": "general",
             "semantic_group_id": "g2", "ner_error": True},
            {"edge_case": None, "domain": "other", "template_family": "general",
             "semantic_group_id": "g3"},
        ]
        result = evaluate(probabilities, targets, labels, {"a": 0.5, "b": 0.6}, records)
        predictions = (probabilities >= [0.5, 0.6]).astype(int)
        for average in ("micro", "macro", "weighted"):
            precision, recall, f1, _ = precision_recall_fscore_support(
                targets, predictions, average=average, zero_division=0
            )
            for name, value in (("precision", precision), ("recall", recall), ("f1", f1)):
                self.assertAlmostEqual(result["metrics"][average][name], value)
        self.assertEqual(result["exact_match"], accuracy_score(targets, predictions))
        self.assertEqual(result["per_label"]["a"]["support"], 2)
        self.assertEqual(result["per_label"]["a"]["false_positives"], 1)
        self.assertEqual(result["per_label"]["a"]["false_negatives"], 1)
        self.assertEqual(result["per_label"]["b"]["false_positives"], 1)
        self.assertEqual(result["per_label"]["b"]["false_negatives"], 1)
        self.assertEqual(result["empty_sets"]["no_positive_targets"], 1)
        self.assertEqual(result["empty_sets"]["empty_outputs"], 2)
        self.assertEqual(result["empty_sets"]["both_empty"], 1)
        self.assertEqual(result["empty_sets"]["no_positive_rate_given_empty_output"], 0.5)
        self.assertEqual(result["slices"]["template_family"]["location_only"]["count"], 2)
        self.assertEqual(result["slices"]["template_family"]["location_only"]["group_count"], 1)
        self.assertEqual(result["slices"]["edge_case"]["<missing>"]["count"], 2)
        self.assertEqual(result["slices"]["ner_error"]["true"]["count"], 2)
        self.assertEqual(result["slices"]["ner_error_flags.partial"]["<missing>"]["count"], 2)
        json.dumps(result, allow_nan=False)

    def test_single_label_metrics_and_empty_denominators(self):
        result = evaluate([[0.9], [0.1], [0.9]], [[1], [0], [0]], ["a"], {"a": 0.5})
        for average in ("micro", "macro", "weighted"):
            self.assertAlmostEqual(result["metrics"][average]["f1"], 2 / 3)
            self.assertAlmostEqual(result["metrics"][average]["precision"], 0.5)
            self.assertEqual(result["metrics"][average]["recall"], 1.0)
        result = evaluate([[0.1], [0.1]], [[0], [0]], ["a"], {"a": 0.5})
        self.assertEqual(result["metrics"]["macro"]["f1"], 0)
        self.assertEqual(result["exact_match"], 1)
        self.assertEqual(result["empty_sets"]["both_empty"], 2)
        result = evaluate([[0.9]], [[1]], ["a"], {"a": 0.5})
        self.assertIsNone(result["empty_sets"]["empty_output_rate_given_no_positives"])
        self.assertIsNone(result["empty_sets"]["no_positive_rate_given_empty_output"])
        result = evaluate([[0.9]], [[1]], ["a"], {"a": 0.5}, [{"edge_case": None}])
        self.assertEqual(result["slices"]["edge_case"]["<missing>"]["count"], 1)

    def test_invalid_thresholds_records_and_metadata(self):
        args = ([[0.1]], [[0]], ["x"])
        for thresholds in ({}, {"x": float("nan")}, {"x": 1.1}, {"x": 0.5, "extra": 0.5}):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                evaluate(*args, thresholds)
        for records in ([], [None], [{"ner_error": "yes"}],
                        [{"ner_error_flags": {"partial": 1}}], [{"domain": "<missing>"}]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                evaluate(*args, {"x": 0.5}, records)


if __name__ == "__main__":
    unittest.main()