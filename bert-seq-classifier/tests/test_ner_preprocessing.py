"""Offline regression tests: fake tokenizer/model, no checkpoint downloads."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import spacy
import torch

from bert_seq_classifier.ner_preprocessing import (  # pyright: ignore[reportMissingImports]
    LocationRemover,
    _model_limit,
    _remove_locations,
    _word_tags,
    preprocess_records,
)


class FakeEncoding(dict):
    def __init__(self, ids, masks, alignments):
        super().__init__(input_ids=ids, attention_mask=masks)
        self.alignments = alignments

    def word_ids(self, batch_index):
        return self.alignments[batch_index]

    def convert_to_tensors(self, kind):
        assert kind == "pt"
        for key in self:
            self[key] = torch.tensor(self[key])
        return self


class FakeTokenizer:
    is_fast = True
    model_max_length = 100
    padding_side = "right"
    truncation_side = "right"
    model_input_names = ["input_ids", "attention_mask"]
    special_tokens_map = {"pad_token": "[PAD]"}

    def __init__(self):
        self.backend_tokenizer = self
        self.backend = "tokenizer-v1"
        self.backend_padding = None
        self.calls = []

    def to_str(self):
        return json.dumps({"model": self.backend, "padding": self.backend_padding, "truncation": None})

    def __call__(self, batches, **kwargs):
        self.calls.append((batches, kwargs))
        self.backend_padding = {"direction": "right"}
        assert kwargs["is_split_into_words"] and not kwargs["truncation"]
        encoded, alignments = [], []
        for words in batches:
            ids = [0]
            word_ids: list[int | None] = [None]
            for index, word in enumerate(words):
                value = {"new": 1, "york": 2, "seattle": 1, "pool": 3}.get(word.lower(), 0)
                ids.append(value)
                word_ids.append(index)
                if word.lower() == "seattle":
                    ids.append(0)  # Deliberately conflicts with the first subword.
                    word_ids.append(index)
            ids.append(0)
            word_ids.append(None)
            encoded.append(ids)
            alignments.append(word_ids)
        width = max(map(len, encoded))
        masks = [[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded]
        alignments = [ids + [None] * (width - len(ids)) for ids in alignments]
        encoded = [ids + [0] * (width - len(ids)) for ids in encoded]
        return FakeEncoding(encoded, masks, alignments)


class FakeConfig:
    max_position_embeddings = 100
    id2label = {0: "O", 1: "B-LOCATION", 2: "I-LOCATION", 3: "B-AMENITY"}

    def to_dict(self):
        return {"max_position_embeddings": self.max_position_embeddings, "id2label": self.id2label}


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))
        self.config = FakeConfig()
        self.calls = []

    def forward(self, input_ids, attention_mask):
        del attention_mask
        self.calls.append((input_ids.shape[0], self.training, torch.is_grad_enabled()))
        return type("Output", (), {"logits": torch.nn.functional.one_hot(input_ids, num_classes=4).float()})()


def make_remover():
    remover = LocationRemover.__new__(LocationRemover)
    remover._nlp = spacy.blank("en")
    remover._tokenizer = FakeTokenizer()
    remover._model = FakeModel()
    remover._device = torch.device("cpu")
    remover._max_length = 100
    return remover


class FakeRemover:
    def __init__(self):
        self.version = "model-a"
        self.calls = []

    def fingerprint(self):
        return self.version

    def preprocess(self, texts, batch_size=16):
        self.calls.append((list(texts), batch_size))
        return [{"text": text.upper(), "tokens": [text], "tags": ["O"]} for text in texts]


class HelperTests(unittest.TestCase):
    def test_offsets_remove_b_and_orphan_i_keep_original_punctuation(self):
        text = "York,  don't\tmiss Seattle!"
        spans = [(0, 4), (4, 5), (7, 9), (9, 12), (13, 17), (18, 25), (25, 26)]
        tags = ["I-LOCATION", "O", "O", "O", "O", "B-LOCATION", "O"]
        self.assertEqual(_remove_locations(text, spans, tags), ", don't miss !")
        self.assertEqual(_remove_locations("New York", [(0, 3), (4, 8)], ["B-LOCATION", "I-LOCATION"]), "")
        self.assertEqual(_remove_locations("  \t", [], []), "")
        with self.assertRaises(ValueError):
            _remove_locations("abc", [(0, 2), (1, 3)], ["O", "O"])

    def test_alignment_selects_first_subword_and_requires_every_word(self):
        self.assertEqual(_word_tags([None, 0, 0, 1, None], [0, 1, 0, 2, 0], 2, {"1": "B-LOCATION", "2": "I-LOCATION"}), ["B-LOCATION", "I-LOCATION"])
        with self.assertRaisesRegex(ValueError, "every input token"):
            _word_tags([None, 0, None], [0, 0, 0], 2, {0: "O"})
        with self.assertRaisesRegex(ValueError, "No label"):
            _word_tags([0], [7], 1, {})

    def test_limits_ignore_unknown_tokenizer_sentinel(self):
        tokenizer = FakeTokenizer()
        tokenizer.model_max_length = 10**30
        self.assertEqual(_model_limit(tokenizer, FakeConfig()), 100)
        tokenizer.model_max_length = 15
        self.assertEqual(_model_limit(tokenizer, FakeConfig()), 15)
        with self.assertRaisesRegex(ValueError, "finite"):
            _model_limit(type("T", (), {"model_max_length": 10**30})(), object())


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.remover = make_remover()

    def test_constructor_requires_location_bio_labels(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                mock.patch("transformers.AutoModelForTokenClassification.from_pretrained", return_value=model):
            for mapping in (None, {}, {0: "O", 1: "B-LOCATION"},
                            {0: "O", 1: "I-LOCATION"}, {0: "B-LOCATION", 1: "I-LOCATION"},
                            {0: "LABEL_0", 1: "LABEL_1"}):
                with self.subTest(mapping=mapping):
                    model.config.id2label = mapping
                    with self.assertRaisesRegex(ValueError, "id2label.*O.*B-LOCATION.*I-LOCATION"):
                        LocationRemover("unused", device="cpu")
            model.config.id2label = {"0": "O", "1": "B-LOCATION", "2": "I-LOCATION", "3": "B-AMENITY"}
            self.assertIsInstance(LocationRemover("unused", device="cpu"), LocationRemover)

    def test_batched_predictions_whitespace_orphan_and_empty(self):
        result = self.remover.preprocess(["  Seattle,  pool! ", "York\tpool", "", "  \n ", "New York"], batch_size=3)
        self.assertEqual(result, [
            {"text": ", pool!", "tokens": ["Seattle", ",", "pool", "!"], "tags": ["B-LOCATION", "O", "B-AMENITY", "O"]},
            {"text": "pool", "tokens": ["York", "pool"], "tags": ["I-LOCATION", "B-AMENITY"]},
            {"text": "", "tokens": [], "tags": []},
            {"text": "", "tokens": [], "tags": []},
            {"text": "", "tokens": ["New", "York"], "tags": ["B-LOCATION", "I-LOCATION"]},
        ])
        self.assertEqual(self.remover._model.calls, [(2, False, False), (1, False, False)])
        self.assertEqual(self.remover.preprocess([]), [])
        self.assertEqual(len(self.remover._tokenizer.calls), 2)

    def test_limit_counts_subwords_and_special_tokens_without_truncating(self):
        self.remover._max_length = 3
        with self.assertRaisesRegex(ValueError, r"index 1.*4 model tokens.*maximum is 3"):
            self.remover.preprocess(["pool", "Seattle"])
        self.assertEqual(self.remover._model.calls, [])
        self.assertFalse(self.remover._tokenizer.calls[0][1]["truncation"])
        self.assertEqual(self.remover.preprocess(["pool"])[0]["text"], "pool")

    def test_validation(self):
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.remover.preprocess([], size)
        with self.assertRaises(TypeError):
            self.remover.preprocess(["ok", None])

    def test_fingerprint_covers_loaded_weights_config_and_tokenizer(self):
        original = self.remover.fingerprint()
        portable = self.remover.fingerprint(include_device=False)
        original_config = self.remover._model.config.to_dict
        self.remover._model.config.to_dict = lambda: {**original_config(), "_name_or_path": "/other/checkpoint"}
        self.assertEqual(portable, self.remover.fingerprint(include_device=False))
        self.remover._model.config.to_dict = original_config
        self.assertEqual(original, self.remover.fingerprint())
        self.assertEqual(original, self.remover.fingerprint(include_device=True))
        self.remover._device = torch.device("cuda")
        self.assertNotEqual(original, self.remover.fingerprint())
        self.assertEqual(portable, self.remover.fingerprint(include_device=False))
        self.remover._device = torch.device("cpu")
        self.remover.preprocess(["Seattle", "pool"])
        self.assertEqual(original, self.remover.fingerprint())
        self.assertEqual(portable, self.remover.fingerprint(include_device=False))
        with torch.no_grad():
            self.remover._model.weight.add_(1)
        weights = self.remover.fingerprint()
        self.assertNotEqual(original, weights)
        new_portable = self.remover.fingerprint(include_device=False)
        self.assertNotEqual(portable, new_portable)
        self.remover._model.config.max_position_embeddings = 42
        config = self.remover.fingerprint()
        self.assertNotEqual(weights, config)
        portable = self.remover.fingerprint(include_device=False)
        self.assertNotEqual(new_portable, portable)
        self.remover._tokenizer.backend = "tokenizer-v2"
        self.assertNotEqual(config, self.remover.fingerprint())
        self.assertNotEqual(portable, self.remover.fingerprint(include_device=False))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "nested" / "cache.json"
        self.remover = FakeRemover()
        self.records = [
            {"id": "1", "query": "first", "ner_tags": ["B-LOCATION"], "annotation": [1]},
            {"id": "2", "query": "second", "ner_tags": ["O"]},
        ]

    def run_cache(self, records=None):
        return preprocess_records(self.records if records is None else records, self.remover, self.path, batch_size=2)

    def test_hit_returns_copies_of_current_records_not_cached_annotations(self):
        first = self.run_cache()
        self.assertEqual(first[0]["input_text"], "FIRST")
        self.assertEqual(first[0]["predicted_ner_tags"], ["O"])
        self.assertEqual(self.records[0]["ner_tags"], ["B-LOCATION"])
        self.assertNotIn("input_text", self.records[0])
        self.records[0]["annotation"] = [2]
        second = self.run_cache()
        self.assertEqual(second[0]["annotation"], [2])
        self.assertIsNot(first[0], self.records[0])
        self.assertEqual(len(self.remover.calls), 1)

    def test_invalidation_query_order_ids_and_fingerprint(self):
        self.run_cache()
        self.records[0]["query"] = "changed"
        self.run_cache()
        self.records.reverse()
        self.run_cache()
        self.records[0]["id"] = "new-id"
        self.run_cache()
        self.remover.version = "model-b"
        self.run_cache()
        self.assertEqual(len(self.remover.calls), 5)

    def test_rejects_tampered_reordered_and_corrupt_cache(self):
        self.run_cache()
        payload = json.loads(self.path.read_text())
        payload["rows"].reverse()
        self.path.write_text(json.dumps(payload))
        self.run_cache()
        payload = json.loads(self.path.read_text())
        payload["rows"][0]["text"] = "tampered"
        self.path.write_text(json.dumps(payload))
        self.run_cache()
        self.path.write_text("{broken")
        self.run_cache()
        self.path.write_text('{"invalid": NaN}')
        self.run_cache()
        self.assertEqual(len(self.remover.calls), 5)

    def test_atomic_failure_preserves_previous_cache_and_cleans_tempfile(self):
        self.run_cache()
        original = self.path.read_bytes()
        self.remover.version = "changed"
        with mock.patch("bert_seq_classifier.ner_preprocessing.os.replace", side_effect=OSError("failed")):
            with self.assertRaisesRegex(OSError, "failed"):
                self.run_cache()
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(self.run_cache([]), [])
        self.assertEqual(self.run_cache([]), [])
        self.assertEqual(len(self.remover.calls), 1)
        with self.assertRaises(ValueError):
            self.run_cache([{"query": "missing id"}])
        with self.assertRaises(ValueError):
            preprocess_records([], self.remover, self.path, 0)
        self.remover.version = "new"
        with mock.patch.object(self.remover, "preprocess", return_value=[]):
            with self.assertRaisesRegex(ValueError, "number of predictions"):
                self.run_cache()


if __name__ == "__main__":
    unittest.main()