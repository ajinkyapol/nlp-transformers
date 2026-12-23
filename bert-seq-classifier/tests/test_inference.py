"""Offline tests using local temporary metadata and fake model objects."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from bert_seq_classifier.data import TASKS
from bert_seq_classifier.inference import Pipeline


LABELS = ["first", "second"]


class FakeRemover:
    def __init__(self, checkpoint, device):
        self.checkpoint = checkpoint
        self.device = device
        self.calls = []
        self.fingerprint_calls = []

    def fingerprint(self, include_device=True):
        self.fingerprint_calls.append(include_device)
        return f"ner-{self.device}" if include_device else "ner-portable"

    def preprocess(self, texts, batch_size):
        self.calls.append((list(texts), batch_size))
        return [{"text": text.replace("Seattle", "").strip(),
                 "tokens": [text], "tags": ["B-LOCATION" if "Seattle" in text else "O"]}
                for text in texts]


class FakeTokenizer:
    model_max_length = 128

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        # Empty input is retained and yields the same score as any other input.
        return {"input_ids": torch.tensor([[len(text)] for text in texts])}


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(num_labels=2, id2label={0: "first", 1: "second"},
                                      max_position_embeddings=128)
        self.calls = []
        self.training = True
        self.device = None
        self.logits = [0.0, -1.0]

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.training = False
        return self

    def __call__(self, input_ids):
        self.calls.append((input_ids.tolist(), self.training, torch.is_grad_enabled(), input_ids.device.type))
        return SimpleNamespace(logits=torch.tensor([self.logits] * len(input_ids)))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "classifiers"
        self.ner = Path(self.temp.name) / "ner"
        self.ner.mkdir()
        self.root.mkdir()
        (self.root / "manifest.json").write_text(json.dumps({"ner_portable_fingerprint": "ner-portable"}), encoding="utf-8")
        self.tokenizers = {}
        self.models = {}
        for task in TASKS:
            task_dir = self.root / task
            (task_dir / "final_model").mkdir(parents=True)
            self.write_json(task, "task_config.json", {"task": task, "labels": LABELS, "max_length": 16})
            self.write_json(task, "thresholds.json", {"task": task, "labels": LABELS,
                                                      "thresholds": {"first": 0.5, "second": 0.3}})
            self.tokenizers[task] = FakeTokenizer()
            self.models[task] = FakeModel()

        patchers = [
            mock.patch("bert_seq_classifier.inference.LocationRemover", side_effect=FakeRemover),
            mock.patch("bert_seq_classifier.inference.AutoTokenizer.from_pretrained", side_effect=self.load_tokenizer),
            mock.patch("bert_seq_classifier.inference.AutoModelForSequenceClassification.from_pretrained", side_effect=self.load_model),
        ]
        self.remover_mock, self.tokenizer_mock, self.model_mock = [patcher.start() for patcher in patchers]
        for patcher in patchers:
            self.addCleanup(patcher.stop)

    def write_json(self, task, name, value):
        (self.root / task / name).write_text(json.dumps(value), encoding="utf-8")

    def load_tokenizer(self, path, **kwargs):
        self.assertEqual(kwargs, {"local_files_only": True})
        self.assertTrue(Path(path).is_absolute())
        return self.tokenizers[Path(path).parent.name]

    def load_model(self, path, **kwargs):
        self.assertEqual(kwargs, {"local_files_only": True})
        self.assertTrue(Path(path).is_absolute())
        return self.models[Path(path).parent.name]

    def make_pipeline(self):
        return Pipeline(self.root, self.ner, device="cpu")

    def test_batch_order_preprocessing_thresholds_and_no_grad(self):
        pipeline = self.make_pipeline()
        self.assertEqual(pipeline.remover.checkpoint, self.ner.resolve())
        self.assertEqual(pipeline.remover.device, "cpu")
        self.assertEqual(pipeline.remover.fingerprint_calls, [False])
        queries = ["Seattle pool", "condo", "Seattle", "", "garden"]
        result = pipeline.predict(queries, batch_size=2)
        self.assertEqual([row["query"] for row in result], queries)
        self.assertEqual([row["input_text"] for row in result], ["pool", "condo", "", "", "garden"])
        self.assertEqual(result[0]["predicted_ner_tags"], ["B-LOCATION"])
        self.assertEqual(result[0]["predicted_ner_tokens"], ["Seattle pool"])
        self.assertEqual(pipeline.remover.calls, [(queries, 2)])
        for task in TASKS:
            self.assertEqual([len(texts) for texts, _ in self.tokenizers[task].calls], [2, 2, 1])
            self.assertEqual(self.tokenizers[task].calls[0],
                             (["pool", "condo"], {"padding": True, "truncation": True,
                                                  "max_length": 16, "return_tensors": "pt"}))
            self.assertEqual([call[1:] for call in self.models[task].calls], [(False, False, "cpu")] * 3)
            self.assertEqual(str(self.models[task].device), "cpu")
            for row in result:
                prediction = row["tasks"][task]
                self.assertEqual(prediction["labels"], ["first"])  # equality is included
                self.assertEqual(prediction["scores"]["first"], 0.5)
                self.assertAlmostEqual(prediction["scores"]["second"], 0.26894142)
        self.assertEqual(self.tokenizer_mock.call_count, 3)
        self.assertEqual(self.model_mock.call_count, 3)

    def test_empty_and_invalid_input(self):
        pipeline = self.make_pipeline()
        self.assertEqual(pipeline.predict([]), [])
        self.assertEqual(pipeline.remover.calls, [])
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                pipeline.predict([], batch_size=size)
        for queries in ("query", ("query",), ["query", None]):
            with self.subTest(queries=queries), self.assertRaises(TypeError):
                pipeline.predict(queries)

    def test_nested_max_length_and_independent_task_metadata(self):
        self.write_json("listing_type", "task_config.json", {"task": "listing_type", "labels": LABELS,
                                                             "config": {"max_length": 7}})
        self.write_json("amenities", "thresholds.json", {"thresholds": {"first": 0.6, "second": 0.2}})
        result = self.make_pipeline().predict(["x"])[0]
        self.assertEqual(self.tokenizers["listing_type"].calls[0][1]["max_length"], 7)
        self.assertEqual(result["tasks"]["amenities"]["labels"], ["second"])
        self.assertEqual(result["tasks"]["listing_type"]["labels"], ["first"])

    def test_missing_local_paths_never_start_loading(self):
        for root, checkpoint in ((self.root / "missing", self.ner), (self.root, self.ner / "missing")):
            with self.subTest(root=root, checkpoint=checkpoint), self.assertRaises(FileNotFoundError):
                Pipeline(root, checkpoint)
        self.remover_mock.assert_not_called()
        self.tokenizer_mock.assert_not_called()

    def test_manifest_required_and_invalid_provenance_fails_before_classifier_loading(self):
        path = self.root / "manifest.json"
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.make_pipeline()
        for manifest in ([], {}, {"ner_portable_fingerprint": None},
                         {"ner_portable_fingerprint": ""}, {"ner_portable_fingerprint": "  "},
                         {"ner_portable_fingerprint": 123}, {"ner_portable_fingerprint": "other"}):
            with self.subTest(manifest=manifest):
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.make_pipeline()
        path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.make_pipeline()
        self.tokenizer_mock.assert_not_called()
        self.model_mock.assert_not_called()

    def test_adapter_checkpoints_are_rejected(self):
        adapter = self.ner / "adapter_config.json"
        adapter.write_text('{}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "complete model"):
            self.make_pipeline()
        self.remover_mock.assert_not_called()
        adapter.unlink()
        adapter = self.root / "listing_type" / "final_model" / "adapter_config.json"
        adapter.write_text('{}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "complete model"):
            self.make_pipeline()
        self.tokenizer_mock.assert_not_called()

    def test_actual_remover_receives_existing_absolute_checkpoint(self):
        from bert_seq_classifier.ner_preprocessing import LocationRemover

        tokenizer = SimpleNamespace(is_fast=True, model_max_length=128)
        model = FakeModel()
        model.config.id2label = {0: "O", 1: "B-LOCATION", 2: "I-LOCATION"}
        with mock.patch("bert_seq_classifier.inference.LocationRemover", LocationRemover), \
                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer) as ner_tokenizer, \
                mock.patch("transformers.AutoModelForTokenClassification.from_pretrained", return_value=model) as ner_model:
            # The classifier loader uses the same tokenizer class, so stop after
            # constructing the real remover rather than loading the classifiers.
            from bert_seq_classifier.inference import _local_model_dir
            remover = LocationRemover(_local_model_dir(self.ner, "NER checkpoint"), device="cpu")
        self.assertIsInstance(remover, LocationRemover)
        ner_tokenizer.assert_called_once_with(str(self.ner.resolve()), use_fast=True)
        ner_model.assert_called_once_with(str(self.ner.resolve()))

    def test_bad_task_config(self):
        base = {"task": "listing_type", "labels": LABELS, "max_length": 16}
        for overrides in ({"task": "wrong"}, {"labels": []}, {"labels": ["x", "x"]},
                          {"labels": ["x", ""]}, {"max_length": None}, {"max_length": True},
                          {"max_length": 0}, {"config": {"max_length": 7}}, {"config": []}):
            with self.subTest(overrides=overrides):
                self.write_json("listing_type", "task_config.json", {**base, **overrides})
                with self.assertRaises(ValueError):
                    self.make_pipeline()

    def test_bad_thresholds(self):
        for value in ({}, {"first": 0.5}, {"first": 0.5, "second": 0.5, "extra": 0.4},
                      {"first": True, "second": 0.5}, {"first": float("nan"), "second": 0.5},
                      {"first": -0.1, "second": 0.5}, {"first": "0.5", "second": 0.5}):
            with self.subTest(thresholds=value):
                self.write_json("listing_type", "thresholds.json", {"thresholds": value})
                with self.assertRaises(ValueError):
                    self.make_pipeline()
        for metadata in ({"task": "wrong"}, {"labels": list(reversed(LABELS))}):
            self.write_json("listing_type", "thresholds.json",
                            {"thresholds": {"first": 0.5, "second": 0.5}, **metadata})
            with self.assertRaises(ValueError):
                self.make_pipeline()

    def test_model_mapping_count_and_limits(self):
        model = self.models["listing_type"]
        cases = [("num_labels", 1), ("id2label", {0: "second", 1: "first"}),
                 ("id2label", {0: "LABEL_0", 1: "LABEL_1"}), ("max_position_embeddings", 8)]
        for attr, value in cases:
            with self.subTest(attr=attr, value=value):
                original = getattr(model.config, attr)
                setattr(model.config, attr, value)
                with self.assertRaises(ValueError):
                    self.make_pipeline()
                setattr(model.config, attr, original)
        self.tokenizers["listing_type"].model_max_length = 8
        with self.assertRaises(ValueError):
            self.make_pipeline()

    def test_rejects_bad_remover_output_and_bad_logits(self):
        pipeline = self.make_pipeline()
        for output in ([], [{"text": "x", "tokens": [], "tags": ["O"]}],
                       [{"text": None, "tokens": [], "tags": []}]):
            with self.subTest(output=output), mock.patch.object(pipeline.remover, "preprocess", return_value=output):
                with self.assertRaises(ValueError):
                    pipeline.predict(["x"])
        self.models["listing_type"].logits = [0.0]
        with self.assertRaisesRegex(ValueError, "shape"):
            pipeline.predict(["x"])
        self.models["listing_type"].logits = [float("nan"), 0.0]
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pipeline.predict(["x"])

    def test_device_detection(self):
        for cuda, mps, expected in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
            with self.subTest(expected=expected), mock.patch("torch.cuda.is_available", return_value=cuda), \
                    mock.patch("torch.backends.mps.is_available", return_value=mps):
                pipeline = Pipeline(self.root, self.ner)
                self.assertEqual(str(pipeline.device), expected)
                self.assertEqual(pipeline.remover.device, expected)


if __name__ == "__main__":
    unittest.main()