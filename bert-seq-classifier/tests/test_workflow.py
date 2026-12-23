"""Offline workflow integrity tests; no model downloads or real NER inference."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bert_seq_classifier import workflow
from bert_seq_classifier.data import TASKS


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()
        self.run = self.root / "run"
        for name in ("allowed_labels.json", "train.jsonl", "validation.jsonl", "test.jsonl"):
            (self.dataset / name).write_text(name, encoding="utf-8")
        self.labels = {task: ["yes"] for task in TASKS}

        def row(id_, text, label=True):
            return {"id": id_, "query": "query-" + id_, "input_text": text,
                    "semantic_group_id": "group-" + id_, "spec_id": "spec-" + id_,
                    **{f"{task}_annotation": ["yes"] if label else [] for task in TASKS}}

        self.source = {
            "train": [row("tr1", "same"), row("tr2", "")],
            "validation": [row("sel", "same", False), row("cal", "other")],
            "test": [row("te1", "same"), row("te2", ""), row("te3", "unique")],
        }
        self.patches = [
            patch.object(workflow, "load_dataset", side_effect=lambda _: (copy.deepcopy(self.source), copy.deepcopy(self.labels))),
            patch.object(workflow, "split_validation", side_effect=lambda rows, seed: (rows[:1], rows[1:])),
            patch.object(workflow, "LocationRemover"),
            patch.object(workflow, "preprocess_records", side_effect=lambda rows, *args: copy.deepcopy(rows)),
        ]
        for patcher in self.patches:
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            if patcher.attribute == "LocationRemover":
                self.remover = mocked.return_value
                self.remover.fingerprint.side_effect = lambda include_device=True: (
                    "fake-ner-fingerprint" if include_device else "fake-portable-fingerprint"
                )

    def prepare(self):
        return workflow.prepare(self.dataset, self.checkpoint, self.run)

    def saved_manifest(self):
        return json.loads((self.run / "manifest.json").read_text(encoding="utf-8"))

    def fake_training(self, task, labels, train, selection, run_dir, **kwargs):
        (Path(run_dir) / task).mkdir()
        return {"config": {"device": "cpu", "batch_size": 2, "max_length": 16}}

    def fake_loading(self, run_dir, task, device):
        metadata = {"task": task, "labels": self.labels[task],
                    "config": {"device": "cpu", "batch_size": 2, "max_length": 16}}
        return metadata, object(), object(), "cpu"

    def fake_predictions(self, model, tokenizer, rows, batch_size, max_length, device):
        return np.full((len(rows), 1), 0.8)

    def task_patches(self):
        patches = [patch.object(workflow, "train_task", side_effect=self.fake_training),
                   patch.object(workflow, "_load_task", side_effect=self.fake_loading),
                   patch.object(workflow, "predict_probabilities", side_effect=self.fake_predictions)]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_prepare_hashes_and_collision_audit(self):
        splits, labels, manifest = self.prepare()
        self.assertEqual(labels, self.labels)
        self.assertEqual(manifest["ner_fingerprint"], "fake-ner-fingerprint")
        self.assertEqual(manifest["ner_portable_fingerprint"], "fake-portable-fingerprint")
        self.remover.fingerprint.assert_any_call()
        self.remover.fingerprint.assert_any_call(include_device=False)
        self.assertEqual(set(manifest["processed_hashes"]), set(workflow._SPLITS))
        self.assertEqual(self.saved_manifest(), manifest)
        again, _, repeated = self.prepare()
        self.assertEqual(again, splits)
        self.assertEqual(repeated, manifest)
        # Object-key order is irrelevant; list order and all record values are not.
        self.assertEqual(workflow._digest({"a": 1, "b": 2}), workflow._digest({"b": 2, "a": 1}))
        audit = json.loads((self.run / "processed_input_audit.json").read_text())
        self.assertEqual(audit["split_pairs"]["train__test"],
                         {"distinct_input_texts": 2, "rows": {"train": 2, "test": 2}})
        self.assertEqual(audit["split_pairs"]["selection__test"]["distinct_input_texts"], 1)
        self.assertEqual(audit["test_seen_in_train"], {"rows": 2, "total_rows": 3, "ids": ["te1", "te2"]})
        self.assertEqual(audit["conflicting_input_texts"], 1)
        self.assertEqual(audit["conflicting_input_texts_by_task"], {task: 1 for task in TASKS})
        collisions = {entry["input_text"]: entry for entry in audit["collisions"]}
        self.assertEqual(collisions[""]["conflicting_tasks"], [])
        self.assertEqual(collisions["same"]["conflicting_tasks"], list(TASKS))
        self.assertEqual({row["id"] for row in collisions["same"]["records"]}, {"tr1", "sel", "te1"})

    def test_prepare_rejects_missing_or_changed_portable_fingerprint(self):
        _, _, manifest = self.prepare()
        path = self.run / "manifest.json"
        for value in (None, "other"):
            altered = dict(manifest)
            if value is None:
                altered.pop("ner_portable_fingerprint")
            else:
                altered["ner_portable_fingerprint"] = value
            workflow._atomic_write(path, altered)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "provenance changed"):
                self.prepare()
            self.assertEqual(self.saved_manifest(), altered)

    def test_conflicts_within_split_and_label_order(self):
        splits, _, _ = self.prepare()
        one = copy.deepcopy(splits["train"][0])
        two = copy.deepcopy(one)
        one.update(id="one", input_text="only in train", amenities_annotation=["a", "b"])
        two.update(id="two", input_text="only in train", amenities_annotation=["b", "a"])
        splits["train"].extend([one, two])
        result = workflow._processed_input_audit(splits)
        self.assertNotIn("only in train", {item["input_text"] for item in result["collisions"]})
        two["listing_type_annotation"] = []
        result = workflow._processed_input_audit(splits)
        collision = next(item for item in result["collisions"] if item["input_text"] == "only in train")
        self.assertEqual(collision["splits"], ["train"])
        self.assertEqual(collision["conflicting_tasks"], ["listing_type"])

    def test_repeated_prepare_rejects_changed_processed_data_and_order(self):
        _, _, original = self.prepare()
        with patch.object(workflow, "preprocess_records", side_effect=lambda rows, *args:
                          [{**row, "input_text": row["input_text"] + "!"} for row in rows]):
            with self.assertRaisesRegex(ValueError, "Processed records changed"):
                self.prepare()
        self.assertEqual(self.saved_manifest(), original)
        with patch.object(workflow, "preprocess_records", side_effect=lambda rows, *args: list(reversed(rows))):
            with self.assertRaisesRegex(ValueError, "IDs or order"):
                self.prepare()
        self.assertEqual(self.saved_manifest(), original)

    def test_interrupted_prepare_retry_and_provenance(self):
        with patch.object(workflow, "preprocess_records", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.prepare()
        pending = self.saved_manifest()
        self.assertNotIn("processed_hashes", pending)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            workflow.final_test("amenities", {name: [] for name in workflow._SPLITS}, self.run)
        (self.dataset / "train.jsonl").write_text("changed")
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            self.prepare()
        self.assertEqual(self.saved_manifest(), pending)
        (self.dataset / "train.jsonl").write_text("train.jsonl")
        _, _, completed = self.prepare()
        self.assertIn("processed_hashes", completed)

    def test_old_incomplete_manifest_can_finish_but_not_use_legacy_tasks(self):
        splits, _, manifest = self.prepare()
        incomplete = {key: value for key, value in manifest.items()
                      if key not in ("processed_hashes", "labels")}
        workflow._atomic_write(self.run / "manifest.json", incomplete)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            workflow.calibrate_task("amenities", splits, self.run)
        self.prepare()
        (self.run / "amenities").mkdir()
        with self.assertRaisesRegex(ValueError, "no training provenance"):
            workflow.fit_and_calibrate("amenities", self.labels, splits, self.run)
        with self.assertRaisesRegex(ValueError, "Missing training provenance"):
            workflow.calibrate_task("amenities", splits, self.run)

    def test_all_splits_checked_before_training_calibration_and_test(self):
        splits, labels, _ = self.prepare()
        self.task_patches()
        workflow.fit_and_calibrate("amenities", labels, splits, self.run)
        for operation in (lambda bad: workflow.fit_and_calibrate("listing_type", labels, bad, self.run),
                          lambda bad: workflow.calibrate_task("amenities", bad, self.run),
                          lambda bad: workflow.final_test("amenities", bad, self.run)):
            for name in workflow._SPLITS:
                for change in ("id", "content", "target", "append"):
                    with self.subTest(operation=operation, split=name, change=change):
                        bad = copy.deepcopy(splits)
                        if change == "id":
                            bad[name][0]["id"] = "wrong"
                        elif change == "content":
                            bad[name][0]["input_text"] += "changed"
                        elif change == "target":
                            bad[name][0]["amenities_annotation"] = ["tampered"]
                        else:
                            bad[name].append(copy.deepcopy(bad["train"][0]))
                        with self.assertRaises(ValueError):
                            operation(bad)
            bad = copy.deepcopy(splits)
            bad["train"].reverse()
            with self.assertRaisesRegex(ValueError, "IDs or order"):
                operation(bad)
            with self.assertRaisesRegex(ValueError, "four prepared splits"):
                operation({"test": splits["test"]})
        self.assertFalse((self.run / "listing_type").exists())
        self.assertFalse((self.run / "listing_type.training_provenance.json").exists())

    def test_resume_calibration_and_slice_without_mutation(self):
        splits, labels, manifest = self.prepare()
        snapshot = copy.deepcopy(splits)
        self.task_patches()
        with patch.object(workflow, "calibrate_task", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                workflow.fit_and_calibrate("amenities", labels, splits, self.run)
        self.assertTrue((self.run / "amenities.training_provenance.json").exists())
        thresholds = workflow.calibrate_task("amenities", splits, self.run, device="cpu")
        self.assertEqual(thresholds["manifest_hash"], workflow._digest(manifest))
        metrics = workflow.final_test("amenities", splits, self.run, device="cpu")
        slices = metrics["slices"]["ner_error_flags.seen_in_train"]
        self.assertEqual(slices["true"]["count"], 2)
        self.assertEqual(slices["false"]["count"], 1)
        self.assertEqual(splits, snapshot)
        self.assertEqual(self.saved_manifest(), manifest)
        self.assertEqual(workflow.final_test("amenities", splits, self.run), metrics)

    def test_rejects_wrong_labels_and_artifact_provenance(self):
        splits, labels, _ = self.prepare()
        self.task_patches()
        wrong = copy.deepcopy(labels)
        wrong["amenities"] = ["other"]
        with self.assertRaisesRegex(ValueError, "Labels do not match"):
            workflow.fit_and_calibrate("amenities", wrong, splits, self.run)
        workflow.fit_and_calibrate("amenities", labels, splits, self.run)
        path = self.run / "amenities.training_provenance.json"
        provenance = json.loads(path.read_text())
        workflow._atomic_write(path, {**provenance, "manifest_hash": "other"})
        for operation in (workflow.calibrate_task, workflow.final_test):
            with self.assertRaisesRegex(ValueError, "provenance"):
                operation("amenities", splits, self.run)
        workflow._atomic_write(path, provenance)
        threshold_path = self.run / "amenities" / "thresholds.json"
        thresholds = json.loads(threshold_path.read_text())
        workflow._atomic_write(threshold_path, {**thresholds, "manifest_hash": "other"})
        with self.assertRaisesRegex(ValueError, "Thresholds"):
            workflow.final_test("amenities", splits, self.run)


if __name__ == "__main__":
    unittest.main()