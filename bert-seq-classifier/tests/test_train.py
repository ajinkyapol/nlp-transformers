"""Offline CPU smoke and behavioral tests with a tiny real Transformers model."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BertConfig, BertModel, PreTrainedTokenizerFast)

from bert_seq_classifier.data import TASKS
from bert_seq_classifier.inference import _check_model, _task_metadata
from bert_seq_classifier.train import predict_probabilities, train_task


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.checkpoint = cls.root / "base"
        cls.checkpoint.mkdir()
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        vocabulary = {word: index for index, word in enumerate(
            ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "house", "pool", "for", "sale"]
        )}
        backend = Tokenizer(models.WordPiece(vocabulary, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", vocabulary["[CLS]"]), ("[SEP]", vocabulary["[SEP]"])],
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
            cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
            model_max_length=32,
        )
        tokenizer.save_pretrained(str(cls.checkpoint))
        torch.manual_seed(7)
        BertModel(BertConfig(
            vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=24, max_position_embeddings=32,
        )).save_pretrained(str(cls.checkpoint))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        cls.temp.cleanup()

    def records(self, task):
        return [
            {"input_text": "house pool", f"{task}_annotation": ["pool"]},
            {"input_text": "", f"{task}_annotation": []},
            {"input_text": "house " * 10, f"{task}_annotation": ["sale", "pool"]},
        ]

    def run_task(self, task, output, config=None, labels=None):
        options = {"device": "cpu", "max_epochs": 1, "max_length": 8, "batch_size": 8}
        options.update(config or {})
        return train_task(task, labels or ["sale", "pool"], self.records(task),
                          self.records(task)[:2], output, self.checkpoint, options)

    def test_one_batch_per_task_save_reload_and_probabilities(self):
        with tempfile.TemporaryDirectory(dir=self.root) as output:
            for task in TASKS:
                with self.subTest(task=task):
                    result = self.run_task(task, output)
                    folder = Path(result["model_dir"])
                    self.assertEqual(folder, Path(output) / task / "final_model")
                    self.assertEqual(result["best_epoch"], 1)
                    self.assertEqual(len(result["history"]), 1)
                    self.assertTrue(math.isfinite(result["best_validation_loss"]))
                    self.assertEqual(result["truncation"]["train"],
                                     {"rows": 3, "truncated": 1, "rate": 1 / 3})
                    self.assertEqual(result["truncation"]["validation"]["truncated"], 0)
                    self.assertEqual(json.loads((folder.parent / "task_config.json").read_text()), result)
                    model = AutoModelForSequenceClassification.from_pretrained(str(folder), local_files_only=True)
                    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
                    self.assertEqual(model.config.problem_type, "multi_label_classification")
                    self.assertEqual(model.config.id2label, {0: "sale", 1: "pool"})
                    (folder.parent / "thresholds.json").write_text(json.dumps({
                        "thresholds": {"sale": 0.5, "pool": 0.5},
                    }))
                    label_order, max_length, _ = _task_metadata(folder.parent, task, "task_config.json")
                    _check_model(task, model, tokenizer, label_order, max_length)
                    self.assertEqual(label_order, ["sale", "pool"])
                    model.train()
                    records = self.records(task)
                    probabilities = predict_probabilities(model, tokenizer, records, 2, 8, "cpu")
                    self.assertTrue(model.training)
                    self.assertEqual(probabilities.shape, (3, 2))
                    self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
                    model.eval()
                    with torch.no_grad():
                        inputs = tokenizer([r["input_text"] for r in records], padding=True,
                                           truncation=True, max_length=8, return_tensors="pt")
                        labels = torch.tensor([[0., 1.], [0., 0.], [1., 1.]])
                        result_with_labels = model(**inputs, labels=labels)
                        expected_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            result_with_labels.logits, labels)
                        np.testing.assert_allclose(probabilities, result_with_labels.logits.sigmoid().numpy(),
                                                   rtol=1e-5, atol=1e-6)
                        torch.testing.assert_close(result_with_labels.loss, expected_loss)
                        validation_inputs = tokenizer([r["input_text"] for r in records[:2]],
                                                      padding=True, truncation=True, max_length=8,
                                                      return_tensors="pt")
                        validation_loss = model(**validation_inputs, labels=labels[:2]).loss.item()
                        self.assertAlmostEqual(result["best_validation_loss"], validation_loss, places=6)
                    empty = predict_probabilities(model, tokenizer, [], 2, 8, "cpu")
                    self.assertEqual(empty.shape, (0, 2))
                    self.assertFalse(model.training)

    def test_early_stopping_restores_first_best_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=self.root) as output:
            with patch("bert_seq_classifier.train._evaluate", side_effect=[0.1, 0.2, 0.2, 0.3]):
                stopped = self.run_task("amenities", Path(output) / "stopped",
                                        {"max_epochs": 8, "patience": 2})
            with patch("bert_seq_classifier.train._evaluate", return_value=0.1):
                first = self.run_task("amenities", Path(output) / "first")
            self.assertTrue(stopped["early_stopped"])
            self.assertEqual(stopped["best_epoch"], 1)
            self.assertEqual(stopped["best_validation_loss"], 0.1)
            self.assertEqual(len(stopped["history"]), 3)
            best_model = AutoModelForSequenceClassification.from_pretrained(stopped["model_dir"], local_files_only=True)
            first_model = AutoModelForSequenceClassification.from_pretrained(first["model_dir"], local_files_only=True)
            for name, value in best_model.state_dict().items():
                torch.testing.assert_close(value, first_model.state_dict()[name], rtol=0, atol=0)

    def test_single_label_head_and_validation(self):
        with tempfile.TemporaryDirectory(dir=self.root) as output:
            records = [{"input_text": "house", "listing_type_annotation": ["house"]}]
            result = train_task("listing_type", ["house"], records, records, output,
                                self.checkpoint, {"device": "cpu", "max_epochs": 1, "max_length": 8})
            model = AutoModelForSequenceClassification.from_pretrained(result["model_dir"], local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(result["model_dir"], local_files_only=True)
            self.assertEqual(predict_probabilities(model, tokenizer, records, 1, 8, "cpu").shape, (1, 1))

    def test_invalid_inputs_and_existing_output(self):
        task = "listing_type"
        good = self.records(task)
        with tempfile.TemporaryDirectory(dir=self.root) as output:
            args = [task, ["sale", "pool"], good, good, output, self.checkpoint,
                    {"device": "cpu", "max_epochs": 1, "max_length": 8}]
            for position, invalid in [
                (0, "unknown"), (1, []), (1, ["sale", "sale"]), (2, []),
                (2, [{"input_text": None, "listing_type_annotation": []}]),
                (2, [{"input_text": "x", "listing_type_annotation": ["unknown"]}]),
                (2, [{"input_text": "x", "listing_type_annotation": ["sale", "sale"]}]),
                (3, [{"input_text": "x"}]), (6, {"batch_size": 0}),
                (6, {"max_epochs": True}), (6, {"learning_rate": float("nan")}),
                (6, {"seed": -1}), (6, {"other": 1}),
            ]:
                bad = args.copy()
                bad[position] = invalid
                with self.subTest(position=position, invalid=invalid), self.assertRaises(ValueError):
                    train_task(*bad)
            self.assertFalse((Path(output) / task).exists())
            (Path(output) / task).mkdir()
            with self.assertRaises(FileExistsError):
                train_task(*args)

    def test_invalid_losses_and_max_length(self):
        with tempfile.TemporaryDirectory(dir=self.root) as output:
            with patch("bert_seq_classifier.train._evaluate", return_value=float("nan")):
                with self.assertRaisesRegex(ValueError, "non-finite validation loss"):
                    self.run_task("amenities", Path(output) / "bad")
            self.assertFalse((Path(output) / "bad" / "amenities" / "task_config.json").exists())
            with self.assertRaisesRegex(ValueError, "exceeds"):
                self.run_task("amenities", Path(output) / "long", {"max_length": 33})
            self.assertFalse((Path(output) / "long" / "amenities").exists())


if __name__ == "__main__":
    unittest.main()