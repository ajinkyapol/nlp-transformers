"""Tests for the dependency-free dataset helpers; no network or training."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bert_seq_classifier import data


LABELS = {
    "listing_type": ["house", "apartment"],
    "listing_status": ["rent", "sale"],
    "amenities": ["pool", "yard"],
}


def record(number, **changes):
    result = {
        "id": f"id-{number}",
        "query": f"query {number}",
        "semantic_group_id": f"group-{number}",
        "spec_id": f"spec-{number}",
        "listing_type_annotation": [],
        "listing_status_annotation": [],
        "amenities_annotation": [],
        "domain": "real_estate",
        "edge_case": None,
        "template_family": "basic",
        "variant_style": "short",
        "transforms": [],
        "extra": {"preserved": True},
    }
    result.update(changes)
    return result


class DatasetFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.write_json("allowed_labels.json", {**LABELS, "other": ["ignored"]})
        for i, name in enumerate(data.SPLITS):
            self.write_split(name, [record(i)])

    def write_json(self, name, value):
        (self.directory / name).write_text(json.dumps(value), encoding="utf-8")

    def write_split(self, name, rows):
        (self.directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def test_load_dataset_order_and_preservation(self):
        rows = [record(7, listing_type_annotation=["apartment"], custom=[1, 2]), record(8)]
        self.write_split("train", rows)
        splits, labels = data.load_dataset(self.directory)
        self.assertEqual(data.TASKS, ("listing_type", "listing_status", "amenities"))
        self.assertEqual(list(splits), ["train", "validation", "test"])
        self.assertEqual(labels, LABELS)
        self.assertEqual(splits["train"], rows)
        self.assertEqual(labels["listing_type"], ["house", "apartment"])

    def test_split_rejects_invalid_json_and_non_objects(self):
        path = self.directory / "train.jsonl"
        for text in ('{"id":', '\n', '[]\n', 'null\n'):
            with self.subTest(text=text):
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, r"train\.jsonl:1"):
                    data.load_split(path, LABELS)

    def test_split_rejects_invalid_fields(self):
        invalid_changes = [
            {"id": " "}, {"query": "\t"}, {"query": 3},
            {"semantic_group_id": None}, {"spec_id": ""},
            {"listing_type_annotation": None},
            {"listing_status_annotation": "rent"},
            {"amenities_annotation": [3]},
            {"amenities_annotation": ["unknown"]},
            {"amenities_annotation": ["pool", "pool"]},
        ]
        for change in invalid_changes:
            with self.subTest(change=change):
                self.write_split("train", [record(1, **change)])
                with self.assertRaisesRegex(ValueError, r"train\.jsonl:1"):
                    data.load_split(self.directory / "train.jsonl", LABELS)
        row = record(1)
        del row["listing_type_annotation"]
        self.write_split("train", [row])
        with self.assertRaisesRegex(ValueError, "listing_type_annotation"):
            data.load_split(self.directory / "train.jsonl", LABELS)

    def test_duplicate_ids_within_split_fail(self):
        self.write_split("train", [record(1), record(2, id="id-1")])
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            data.load_split(self.directory / "train.jsonl", LABELS)

    def test_cross_split_leakage_fails_for_every_identity_field(self):
        for field in data.IDENTITY_FIELDS:
            with self.subTest(field=field):
                self.write_split("train", [record(0)])
                self.write_split("validation", [record(1, **{field: record(0)[field]})])
                with self.assertRaisesRegex(ValueError, field):
                    data.load_dataset(self.directory)

    def test_repeated_group_spec_and_query_within_split_allowed(self):
        self.write_split("train", [record(0), record(3, semantic_group_id="group-0",
                                                       spec_id="spec-0", query="query 0")])
        splits, _ = data.load_dataset(self.directory)
        self.assertEqual(len(splits["train"]), 2)

    def test_bad_vocabulary_rejected(self):
        for replacement in (None, [], ["house", "house"], [""], [42], "house"):
            with self.subTest(replacement=replacement):
                labels = copy.deepcopy(LABELS)
                labels["listing_type"] = replacement
                self.write_json("allowed_labels.json", labels)
                with self.assertRaisesRegex(ValueError, "listing_type"):
                    data.load_dataset(self.directory)
        self.write_json("allowed_labels.json", [])
        with self.assertRaisesRegex(ValueError, "object"):
            data.load_dataset(self.directory)


class MultiHotTests(unittest.TestCase):
    def test_order_and_empty(self):
        self.assertEqual(data.multi_hot(["yard", "pool"], ["pool", "other", "yard"]),
                         [1.0, 0.0, 1.0])
        self.assertEqual(data.multi_hot([], ["pool", "yard"]), [0.0, 0.0])
        self.assertEqual(data.multi_hot(["pool", "pool"], ["pool"]), [1.0])
        self.assertEqual(data.multi_hot([], []), [])

    def test_unknown_and_malformed_inputs(self):
        for values, labels in [(["unknown"], ["pool"]), ("pool", ["pool"]),
                               ([1], ["pool"]), ([], ["pool", "pool"]),
                               ([], [None])]:
            with self.subTest(values=values, labels=labels), self.assertRaises(ValueError):
                data.multi_hot(values, labels)


class SplitValidationTests(unittest.TestCase):
    def test_deterministic_balanced_and_disjoint(self):
        rows = [record(i, semantic_group_id=f"group-{i // 2}",
                       spec_id=f"spec-{i // 2}",
                       amenities_annotation=["pool"] if i % 4 < 2 else [])
                for i in range(24)]
        original = copy.deepcopy(rows)
        first, second = data.split_validation(rows)
        self.assertEqual((first, second), data.split_validation(rows, seed=42))
        self.assertNotEqual(first, data.split_validation(rows, seed=17)[0])
        self.assertEqual((len(first), len(second)), (12, 12))
        self.assertEqual(rows, original)
        self.assertEqual({r["id"] for r in first} | {r["id"] for r in second},
                         {r["id"] for r in rows})
        for field in data.IDENTITY_FIELDS:
            self.assertTrue({r[field] for r in first}.isdisjoint(r[field] for r in second))
        self.assertEqual(first, [row for row in rows if row in first])
        self.assertEqual(second, [row for row in rows if row in second])

    def test_shared_spec_and_query_link_groups_transitively(self):
        rows = [record(0), record(1, spec_id="spec-0"),
                record(2, query="query 1"), record(3)]
        first, second = data.split_validation(rows)
        for field in data.IDENTITY_FIELDS:
            self.assertTrue({r[field] for r in first}.isdisjoint(r[field] for r in second))
        self.assertIn({"id-0", "id-1", "id-2"},
                      [{r["id"] for r in first}, {r["id"] for r in second}])

    def test_unavoidable_single_label_coverage_warns(self):
        rows = [record(0, amenities_annotation=["pool"]), record(1)]
        with self.assertWarnsRegex(UserWarning, "amenities:pool"):
            data.split_validation(rows)

    def test_equal_size_swap_improves_coverage_without_changing_balance(self):
        rows = [record(0), record(1), record(2, amenities_annotation=["pool"]),
                record(3, amenities_annotation=["pool"])]
        selection, calibration = data.split_validation(rows, seed=42)
        self.assertEqual((len(selection), len(calibration)), (2, 2))
        self.assertTrue(any("pool" in row["amenities_annotation"] for row in selection))
        self.assertTrue(any("pool" in row["amenities_annotation"] for row in calibration))

    def test_impossible_or_invalid_input(self):
        for rows in ([], [record(1)], [record(1), record(2, semantic_group_id="group-1")],
                     [record(1), record(2, query="")],
                     [record(1), record(2, amenities_annotation=None)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                data.split_validation(rows)


class AuditTests(unittest.TestCase):
    def test_row_group_label_and_slice_counts(self):
        rows = [
            record(0, listing_type_annotation=["house"], amenities_annotation=["pool", "yard"],
                   transforms=["typo", "typo"], edge_case="no_hoa"),
            record(1, semantic_group_id="group-0", listing_type_annotation=["house"],
                   transforms=["typo", "reorder"]),
            record(2, listing_type_annotation=[], amenities_annotation=["pool"],
                   domain="out_of_domain", transforms=[]),
        ]
        summary = data.audit({"sample": rows, "empty": []}, LABELS)
        result = summary["sample"]
        self.assertEqual((result["rows"], result["groups"]), (3, 2))
        task = result["tasks"]["listing_type"]
        self.assertEqual((task["positive_rows"], task["negative_rows"]), (2, 1))
        self.assertEqual((task["positive_groups"], task["negative_groups"]), (1, 1))
        self.assertEqual(task["labels_per_row"], {0: 1, 1: 2})
        self.assertEqual(task["labels"]["house"], {"positive_rows": 2, "negative_rows": 1,
                                                   "positive_groups": 1, "negative_groups": 1})
        self.assertEqual(task["labels"]["apartment"]["negative_groups"], 2)
        self.assertEqual(result["tasks"]["amenities"]["labels"]["pool"]["positive_groups"], 2)
        self.assertEqual(result["slices"]["edge_case"], [
            {"value": None, "rows": 2, "groups": 2},
            {"value": "no_hoa", "rows": 1, "groups": 1},
        ])
        self.assertEqual(result["slices"]["transforms"], [
            {"value": "reorder", "rows": 1, "groups": 1},
            {"value": "typo", "rows": 2, "groups": 1},
        ])
        self.assertEqual(summary["empty"]["tasks"]["amenities"]["negative_rows"], 0)
        json.dumps(summary)


if __name__ == "__main__":
    unittest.main()