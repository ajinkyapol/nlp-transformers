"""Offline integration of preparation, training, calibration, testing and inference."""

import json
from itertools import combinations
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertForTokenClassification, BertModel, PreTrainedTokenizerFast

from bert_seq_classifier import workflow
from bert_seq_classifier.data import TASKS, multi_hot
from bert_seq_classifier.inference import Pipeline
from bert_seq_classifier.train import predict_probabilities


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        self.base = self.root / "base"
        self.ner = self.root / "ner"
        self.dataset = self.root / "dataset"
        self.run_dir = self.root / "run"
        for directory in (self.base, self.ner, self.dataset):
            directory.mkdir()

        words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "house", "apartment",
                 "pool", "garden", "sale", "rent", "boston", "seattle", "train",
                 "validation", "test", "one", "two", "three", "four", "five", "six",
                 "seven", "eight"]
        vocab = {word: index for index, word in enumerate(words)}
        backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
            cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
            model_max_length=32,
        )
        tokenizer.save_pretrained(str(self.base))
        tokenizer.save_pretrained(str(self.ner))
        model_options = dict(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=24,
                             max_position_embeddings=32)
        torch.manual_seed(7)
        BertModel(BertConfig(**model_options)).save_pretrained(str(self.base))
        ner_labels = {0: "O", 1: "B-LOCATION", 2: "I-LOCATION"}
        ner_config = BertConfig(**model_options, id2label=ner_labels,
                                label2id={label: index for index, label in ner_labels.items()})
        BertForTokenClassification(ner_config).save_pretrained(str(self.ner))

        self.labels = {"listing_type": ["house", "apartment"],
                       "listing_status": ["sale", "rent"],
                       "amenities": ["pool", "garden"]}
        (self.dataset / "allowed_labels.json").write_text(json.dumps(self.labels), encoding="utf-8")
        numbers = ("one", "two", "three", "four", "five", "six", "seven", "eight")
        self.source = {}
        for split, count in (("train", 4), ("validation", 8), ("test", 5)):
            rows = []
            for index in range(count):
                # Two validation rows share a group; all other identifiers are unique.
                group = index // 2 if split == "validation" else index
                choices = ([0], [1], [0, 1], [])[index % 4]
                rows.append({
                    "id": f"{split}-{index}",
                    "semantic_group_id": f"{split}-group-{group}",
                    "spec_id": f"{split}-spec-{index}",
                    "query": f"{split} {numbers[index]} house pool boston",
                    **{f"{task}_annotation": [self.labels[task][i] for i in choices]
                       for task in TASKS},
                })
            self.source[split] = rows
            (self.dataset / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )

    def read_json(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_local_workflow_and_pipeline(self):
        splits, labels, manifest = workflow.prepare(
            self.dataset, self.ner, self.run_dir, seed=42, batch_size=4, device="cpu"
        )
        self.assertEqual(labels, self.labels)
        self.assertEqual(manifest, self.read_json(self.run_dir / "manifest.json"))
        self.assertEqual({name: len(rows) for name, rows in splits.items()},
                         {"train": 4, "selection": 4, "calibration": 4, "test": 5})
        for field in ("id", "semantic_group_id", "spec_id", "query"):
            for left, right in combinations(splits, 2):
                self.assertTrue({row[field] for row in splits[left]}.isdisjoint(
                    {row[field] for row in splits[right]}), (field, left, right))
        self.assertEqual({row["id"] for name in ("selection", "calibration") for row in splits[name]},
                         {row["id"] for row in self.source["validation"]})
        for name, rows in splits.items():
            self.assertEqual([row["id"] for row in rows], manifest["split_ids"][name])
            self.assertEqual(workflow._digest(rows), manifest["processed_hashes"][name])
            self.assertTrue(all(isinstance(row["input_text"], str) for row in rows))
        repeated_splits, repeated_labels, repeated_manifest = workflow.prepare(
            self.dataset, self.ner, self.run_dir, seed=42, batch_size=4, device="cpu"
        )
        self.assertEqual((repeated_splits, repeated_labels, repeated_manifest), (splits, labels, manifest))

        settings = {"max_length": 16, "batch_size": 4, "max_epochs": 1, "device": "cpu"}
        results, final_metrics = {}, {}
        for task in TASKS:
            with self.subTest(task=task):
                results[task] = workflow.fit_and_calibrate(
                    task, labels, splits, self.run_dir, model_name=self.base, config=settings
                )
                training, calibration = results[task]["training"], results[task]["calibration"]
                task_dir = self.run_dir / task
                self.assertEqual(training, self.read_json(task_dir / "task_config.json"))
                self.assertEqual(training["task"], task)
                self.assertEqual(training["labels"], labels[task])
                self.assertEqual(training["best_epoch"], 1)
                self.assertEqual(len(training["history"]), 1)
                for key, value in settings.items():
                    self.assertEqual(training["config"][key], value)
                self.assertEqual(calibration, self.read_json(task_dir / "thresholds.json"))
                self.assertEqual(calibration["manifest_hash"], workflow._digest(manifest))
                self.assertEqual(calibration["task"], task)
                self.assertEqual(calibration["labels"], labels[task])
                self.assertEqual(set(calibration["thresholds"]), set(labels[task]))
                self.assertTrue(all(0 <= value <= 1 for value in calibration["thresholds"].values()))
                final_metrics[task] = workflow.final_test(task, splits, self.run_dir, device="cpu")
                self.assertEqual(final_metrics[task], self.read_json(task_dir / "test_metrics.json"))

        pipeline = Pipeline(self.run_dir, self.ner, device="cpu")
        self.assertEqual(pipeline.remover.fingerprint(include_device=False), manifest["ner_portable_fingerprint"])
        queries = [row["query"] for row in splits["test"]] + [""]
        predictions = pipeline.predict(queries, batch_size=4)
        self.assertEqual(len(predictions), len(queries))
        self.assertEqual([row["query"] for row in predictions], queries)
        self.assertEqual(predictions[-1]["input_text"], "")
        self.assertEqual(predictions[-1]["predicted_ner_tokens"], [])
        self.assertEqual(predictions[-1]["predicted_ner_tags"], [])
        for prepared, prediction in zip(splits["test"], predictions):
            self.assertEqual(prediction["input_text"], prepared["input_text"])
            self.assertEqual(prediction["predicted_ner_tags"], prepared["predicted_ner_tags"])
            self.assertEqual(len(prediction["predicted_ner_tags"]), len(prediction["predicted_ner_tokens"]))
        self.assertEqual(pipeline.remover.fingerprint(include_device=False), manifest["ner_portable_fingerprint"])

        for task in TASKS:
            with self.subTest(task=task):
                metadata, model, tokenizer, device = workflow._load_task(self.run_dir, task, "cpu")
                self.assertEqual(metadata["labels"], labels[task])
                records = splits["test"] + [{"input_text": ""}]
                probabilities = predict_probabilities(model, tokenizer, records, 4, 16, device)
                thresholds = results[task]["calibration"]["thresholds"]
                expected = probabilities >= np.array([thresholds[label] for label in labels[task]])
                for index, prediction in enumerate(predictions):
                    output = prediction["tasks"][task]
                    self.assertEqual(list(output["scores"]), labels[task])
                    np.testing.assert_allclose(list(output["scores"].values()), probabilities[index],
                                               rtol=1e-5, atol=1e-6)
                    self.assertEqual(output["labels"], [label for label, selected in
                                                       zip(labels[task], expected[index]) if selected])
                targets = np.asarray([multi_hot(row[f"{task}_annotation"], labels[task])
                                      for row in splits["test"]], dtype=int)
                binary = expected[:len(targets)].astype(int)
                metrics = final_metrics[task]
                self.assertEqual(metrics["count"], len(targets))
                self.assertEqual(metrics["labels"], labels[task])
                self.assertEqual(metrics["thresholds"], thresholds)
                self.assertAlmostEqual(metrics["exact_match"], accuracy_score(targets, binary))
                precision, recall, f1, _ = precision_recall_fscore_support(
                    targets, binary, average="micro", zero_division=0
                )
                for key, value in (("precision", precision), ("recall", recall), ("f1", f1)):
                    self.assertAlmostEqual(metrics["metrics"]["micro"][key], value)
                for index, label in enumerate(labels[task]):
                    actual, predicted = targets[:, index].astype(bool), binary[:, index].astype(bool)
                    per_label = metrics["per_label"][label]
                    self.assertEqual(per_label["support"], int(actual.sum()))
                    self.assertEqual(per_label["false_positives"], int((~actual & predicted).sum()))
                    self.assertEqual(per_label["false_negatives"], int((actual & ~predicted).sum()))


if __name__ == "__main__":
    unittest.main()