"""Predict and remove location tokens without consulting gold annotations.

``tokens`` and ``tags`` describe the original, non-whitespace spaCy tokens;
the processed text is obtained by deleting their original character spans.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

PREPROCESSING_VERSION = "location-removal-v1"
_CACHE_VERSION = 1


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _remove_locations(text: str, offsets: list[tuple[int, int]], tags: list[str]) -> str:
    """Remove each predicted LOCATION token, including orphan I-LOCATIONs."""
    if len(offsets) != len(tags):
        raise ValueError("Token offsets and predicted tags must have the same length")
    pieces: list[str] = []
    cursor = 0
    for (start, end), tag in zip(offsets, tags):
        if not (cursor <= start < end <= len(text)):
            raise ValueError("Token offsets must be ordered, non-overlapping, and within the original text")
        pieces.append(text[cursor:start])
        if tag not in {"B-LOCATION", "I-LOCATION"}:
            pieces.append(text[start:end])
        cursor = end
    pieces.append(text[cursor:])
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


def _word_tags(word_ids: list[int | None], predicted_ids: list[int], word_count: int, id2label: dict) -> list[str]:
    """Use exactly the first subword prediction, as in the training notebook."""
    if len(word_ids) != len(predicted_ids):
        raise ValueError("Subword alignment and prediction lengths differ")
    tags: list[str | None] = [None] * word_count
    for word_id, prediction in zip(word_ids, predicted_ids):
        if word_id is None:
            continue
        if not 0 <= word_id < word_count:
            raise ValueError(f"Invalid tokenizer word ID: {word_id}")
        if tags[word_id] is None:
            label = id2label.get(prediction, id2label.get(str(prediction)))
            if not isinstance(label, str):
                raise ValueError(f"No label for predicted class ID {prediction}")
            tags[word_id] = label
    if any(tag is None for tag in tags):
        raise ValueError("Tokenizer did not produce a subword for every input token; no predictions were discarded")
    return [tag for tag in tags if tag is not None]


def _model_limit(tokenizer: Any, config: Any) -> int:
    # Hugging Face uses a huge sentinel when tokenizer.model_max_length is unknown.
    limits = [getattr(tokenizer, "model_max_length", None), getattr(config, "max_position_embeddings", None)]
    finite = [value for value in limits if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 1_000_000_000]
    if not finite:
        raise ValueError("Cannot determine a finite model maximum sequence length")
    return min(finite)


class LocationRemover:
    """Batched first-subword NER inference using a matching model/tokenizer checkpoint."""

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        import spacy
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._nlp = spacy.blank("en")
        self._tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), use_fast=True)
        if not self._tokenizer.is_fast:
            raise ValueError("LocationRemover requires a fast tokenizer with word_ids support")
        self._model = AutoModelForTokenClassification.from_pretrained(str(checkpoint))
        id2label = getattr(self._model.config, "id2label", None)
        if (not isinstance(id2label, dict)
                or any(label not in id2label.values() for label in ("O", "B-LOCATION", "I-LOCATION"))):
            raise ValueError("NER model id2label must include O, B-LOCATION, and I-LOCATION")
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        self._model.to(self._device)
        self._model.eval()
        self._max_length = _model_limit(self._tokenizer, self._model.config)

    def preprocess(self, texts: list[str], batch_size: int = 16) -> list[dict]:
        """Return processed text and original word-level predictions in input order."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise TypeError("texts must be a list of strings")
        if not texts:
            return []

        import torch

        results: list[dict] = []
        self._model.eval()
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            docs = list(self._nlp.pipe(batch))
            words = [[token for token in doc if not token.is_space] for doc in docs]
            batch_results: list[dict | None] = [None] * len(batch)
            active = [index for index, tokens in enumerate(words) if tokens]
            for index in range(len(batch)):
                if not words[index]:
                    batch_results[index] = {"text": "", "tokens": [], "tags": []}
            if active:
                encoded = self._tokenizer(
                    [[token.text for token in words[index]] for index in active],
                    is_split_into_words=True, padding=True, truncation=False,
                    return_attention_mask=True,
                )
                for position, index in enumerate(active):
                    length = sum(encoded["attention_mask"][position])
                    if length > self._max_length:
                        raise ValueError(f"Input at index {start + index} has {length} model tokens including special tokens; maximum is {self._max_length}. No truncation is allowed.")
                alignments = [encoded.word_ids(batch_index=position) for position in range(len(active))]
                encoded.convert_to_tensors("pt")
                inputs = {key: value.to(self._device) for key, value in encoded.items()}
                with torch.no_grad():
                    predicted = self._model(**inputs).logits.argmax(dim=-1).cpu().tolist()
                if len(predicted) != len(active):
                    raise ValueError("Model returned an unexpected number of predictions")
                for position, index in enumerate(active):
                    tokens = words[index]
                    tags = _word_tags(alignments[position], predicted[position], len(tokens), self._model.config.id2label)
                    offsets = [(token.idx, token.idx + len(token.text)) for token in tokens]
                    batch_results[index] = {
                        "text": _remove_locations(batch[index], offsets, tags),
                        "tokens": [token.text for token in tokens],
                        "tags": tags,
                    }
            results.extend(result for result in batch_results if result is not None)
        return results

    def fingerprint(self, include_device: bool = True) -> str:
        """Hash the actual loaded weights, config and tokenizer state, not checkpoint paths.

        This intentionally re-hashes weights on each call so in-memory changes invalidate
        caches too. Runtime versions are included because tokenization can change.
        Exclude the device for portable artifact verification, not preprocessing caches.
        """
        import torch
        import transformers

        tokenizer = self._tokenizer
        backend = json.loads(tokenizer.backend_tokenizer.to_str())
        # These are mutated by tokenizer calls and are explicitly set by preprocess.
        backend.pop("padding", None)
        backend.pop("truncation", None)
        model_config = self._model.config.to_dict()
        # Transformers records the loading path even when model contents are identical.
        model_config.pop("_name_or_path", None)
        model_config.pop("name_or_path", None)
        metadata = {
            "preprocessing_version": PREPROCESSING_VERSION,
            "spacy": version("spacy"), "tokenizers": version("tokenizers"),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "model_class": type(self._model).__module__ + "." + type(self._model).__qualname__,
            "model_config": model_config,
            "tokenizer_class": type(tokenizer).__module__ + "." + type(tokenizer).__qualname__,
            "tokenizer_backend": backend,
            "tokenizer_settings": {
                "model_max_length": tokenizer.model_max_length,
                "padding_side": tokenizer.padding_side,
                "truncation_side": tokenizer.truncation_side,
                "model_input_names": tokenizer.model_input_names,
                "special_tokens_map": {key: str(value) for key, value in tokenizer.special_tokens_map.items()},
            },
        }
        if include_device:
            metadata["device"] = str(self._device)
        digest = hashlib.sha256(_json_bytes(metadata))
        for name, tensor in sorted(self._model.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(_json_bytes([name, str(value.dtype), list(value.shape)]))
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()


def _valid_cached_rows(rows: Any, ids: list[Any]) -> bool:
    return (
        isinstance(rows, list) and len(rows) == len(ids)
        and all(isinstance(row, dict) and set(row) == {"id", "text", "tags", "tokens"}
            and _json_bytes(row["id"]) == _json_bytes(row_id)
                and isinstance(row.get("text"), str)
                and isinstance(row.get("tags"), list)
                and all(isinstance(tag, str) for tag in row["tags"])
                and isinstance(row.get("tokens"), list)
                and all(isinstance(token, str) for token in row["tokens"])
                and len(row["tags"]) == len(row["tokens"])
                for row, row_id in zip(rows, ids))
    )


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def preprocess_records(records: list[dict], remover: LocationRemover, cache_file: Path, batch_size: int = 16) -> list[dict]:
    """Cache predictions by ordered IDs/queries and the loaded NER fingerprint.

    Cached data never replaces caller-supplied annotations or other record fields.
    Invalid or stale caches are recomputed and replaced atomically.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(records, list) or any(not isinstance(row, dict) or "id" not in row or not isinstance(row.get("query"), str) for row in records):
        raise ValueError("records must be a list of dictionaries with an id and string query")
    ids = [row["id"] for row in records]
    provenance = {
        "cache_version": _CACHE_VERSION,
        "source_fingerprint": _digest([[row["id"], row["query"]] for row in records]),
        "model_fingerprint": remover.fingerprint(),
    }
    path = Path(cache_file)
    try:
        with path.open(encoding="utf-8") as handle:
            cached = json.load(handle, parse_constant=_reject_json_constant)
    except (FileNotFoundError, ValueError, UnicodeDecodeError):
        cached = None
    rows = cached.get("rows") if isinstance(cached, dict) else None
    if not (isinstance(cached, dict) and cached.get("provenance") == provenance
            and _valid_cached_rows(rows, ids) and cached.get("rows_fingerprint") == _digest(rows)):
        predictions = remover.preprocess([row["query"] for row in records], batch_size=batch_size)
        if not isinstance(predictions, list) or len(predictions) != len(records):
            raise ValueError("Remover returned an unexpected number of predictions")
        if any(not isinstance(prediction, dict) for prediction in predictions):
            raise ValueError("Remover returned an invalid prediction")
        rows = [{"id": row_id, "text": pred.get("text"), "tags": pred.get("tags"), "tokens": pred.get("tokens")} for row_id, pred in zip(ids, predictions)]
        if not _valid_cached_rows(rows, ids):
            raise ValueError("Remover returned invalid text, tokens, or tags")
        _atomic_write(path, {"provenance": provenance, "rows": rows, "rows_fingerprint": _digest(rows)})
    assert isinstance(rows, list)
    return [{**record, "input_text": row["text"], "predicted_ner_tags": list(row["tags"])} for record, row in zip(records, rows)]