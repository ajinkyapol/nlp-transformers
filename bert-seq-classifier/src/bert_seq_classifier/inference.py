"""Local NER-aware inference for three independently trained classifiers.

Each ``classifier_root/<task>/`` contains ``task_config.json``,
``thresholds.json`` and ``final_model/`` (a saved Transformers model and
tokenizer). The task config is ``{"task": name, "labels": [ordered labels],
"max_length": positive_integer}``; ``max_length`` may instead be under
``config``. The model's ``id2label`` must encode that exact order. The
threshold file has ``{"thresholds": {label: number, ...}}``; additional
calibration metadata is allowed. All three task directories are required.
``train_task`` writes the model and task config; calibration must separately
write ``thresholds.json``. The root manifest must contain the portable NER
fingerprint produced by preparation; inference rejects a different remover.

``Pipeline(root, ner_checkpoint, device=None).predict(queries, batch_size=16)``
returns one dictionary per string, in order, containing ``query``,
``input_text``, ``predicted_ner_tokens``, ``predicted_ner_tags`` and ``tasks``.
Each task maps to ``{"labels": [selected labels], "scores": {label: float}}``.
Selection uses probability >= threshold, matching calibration. Classifier
inputs are truncated to their explicit training max length; the NER remover
uses its own no-truncation policy. No annotations are consumed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import TASKS
from .ner_preprocessing import LocationRemover


def _read_object(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _local_model_dir(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{description} is not a local directory: {path}")
    # Transformers may follow an adapter's base_model_name_or_path, which can
    # be a remote Hub ID even when the adapter directory itself is local.
    if (path / "adapter_config.json").exists():
        raise ValueError(f"{description} must be a complete model, not an adapter")
    return path


def _task_metadata(task_dir: Path, task: str, metadata_name: str = "task_config.json") -> tuple[list[str], int, dict[str, float]]:
    metadata = _read_object(task_dir / metadata_name)
    if metadata.get("task") != task:
        raise ValueError(f"{task}: task_config task must match directory name")
    labels = metadata.get("labels")
    if (not isinstance(labels, list) or not labels
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError(f"{task}: labels must be a nonempty list of unique nonempty strings")

    config = metadata.get("config", {})
    if not isinstance(config, dict):
        raise ValueError(f"{task}: config must be an object")
    direct, nested = metadata.get("max_length"), config.get("max_length")
    if direct is not None and nested is not None and direct != nested:
        raise ValueError(f"{task}: conflicting max_length values")
    max_length = direct if direct is not None else nested
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"{task}: max_length must be an explicit positive integer")

    calibration = _read_object(task_dir / "thresholds.json")
    if "task" in calibration and calibration["task"] != task:
        raise ValueError(f"{task}: threshold task does not match")
    if "labels" in calibration and calibration["labels"] != labels:
        raise ValueError(f"{task}: threshold label order does not match")
    thresholds = calibration.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != set(labels):
        raise ValueError(f"{task}: thresholds must contain exactly the configured labels")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or not 0 <= value <= 1
           for value in thresholds.values()):
        raise ValueError(f"{task}: thresholds must be finite numbers in [0, 1]")
    return labels, max_length, {label: float(thresholds[label]) for label in labels}


def _check_model(task: str, model, tokenizer, labels: list[str], max_length: int) -> None:
    config = model.config
    if getattr(config, "num_labels", None) != len(labels):
        raise ValueError(f"{task}: model num_labels does not match labels")
    mapping = getattr(config, "id2label", None)
    if not isinstance(mapping, dict) or len(mapping) != len(labels) or any(
        mapping.get(index, mapping.get(str(index))) != label
        for index, label in enumerate(labels)
    ):
        raise ValueError(f"{task}: model id2label does not match ordered labels")
    for limit in (getattr(config, "max_position_embeddings", None),
                  getattr(tokenizer, "model_max_length", None)):
        if isinstance(limit, int) and not isinstance(limit, bool) and 0 < limit < 1_000_000_000 and max_length > limit:
            raise ValueError(f"{task}: max_length exceeds model or tokenizer limit {limit}")


class Pipeline:
    """Load only local artifacts; device defaults to CUDA, then MPS, then CPU."""

    def __init__(self, classifier_root: str | Path, ner_checkpoint: str | Path, device: str | None = None):
        root = Path(classifier_root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Classifier root is not a local directory: {root}")
        manifest = _read_object(root / "manifest.json")
        expected_fingerprint = manifest.get("ner_portable_fingerprint")
        if not isinstance(expected_fingerprint, str) or not expected_fingerprint.strip():
            raise ValueError("Run manifest must contain a nonempty ner_portable_fingerprint")
        checkpoint = _local_model_dir(Path(ner_checkpoint), "NER checkpoint")
        self.device = torch.device(device if device is not None else (
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else "cpu"
        ))
        # A resolved existing directory prevents LocationRemover's loader from
        # interpreting the checkpoint as a Hub repository identifier.
        self.remover = LocationRemover(checkpoint, device=str(self.device))
        if self.remover.fingerprint(include_device=False) != expected_fingerprint:
            raise ValueError("NER portable fingerprint does not match run manifest")
        self._tasks = {}
        for task in TASKS:
            task_dir = root / task
            labels, max_length, thresholds = _task_metadata(task_dir, task)
            model_dir = _local_model_dir(task_dir / "final_model", "Classifier model")
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
            _check_model(task, model, tokenizer, labels, max_length)
            model.to(self.device)
            model.eval()
            self._tasks[task] = (labels, max_length, thresholds, tokenizer, model)

    def predict(self, queries: list[str], batch_size: int = 16) -> list[dict]:
        """Predict all tasks from NER-processed strings, preserving input order."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(queries, list) or any(not isinstance(query, str) for query in queries):
            raise TypeError("queries must be a list of strings")
        if not queries:
            return []
        processed = self.remover.preprocess(queries, batch_size=batch_size)
        if not isinstance(processed, list) or len(processed) != len(queries):
            raise ValueError("LocationRemover returned an unexpected number of predictions")
        results = []
        for query, row in zip(queries, processed):
            if (not isinstance(row, dict) or not isinstance(row.get("text"), str)
                    or not isinstance(row.get("tokens"), list) or not isinstance(row.get("tags"), list)
                    or len(row["tokens"]) != len(row["tags"])
                    or any(not isinstance(item, str) for item in row["tokens"] + row["tags"])):
                raise ValueError("LocationRemover returned invalid text, tokens, or tags")
            results.append({"query": query, "input_text": row["text"],
                            "predicted_ner_tokens": list(row["tokens"]),
                            "predicted_ner_tags": list(row["tags"]), "tasks": {}})
        for task, (labels, max_length, thresholds, tokenizer, model) in self._tasks.items():
            model.eval()
            for start in range(0, len(results), batch_size):
                batch = results[start:start + batch_size]
                encoded = tokenizer([row["input_text"] for row in batch], padding=True,
                                    truncation=True, max_length=max_length, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in encoded.items()}
                with torch.no_grad():
                    logits = model(**inputs).logits
                    if tuple(logits.shape) != (len(batch), len(labels)):
                        raise ValueError(f"{task}: model returned unexpected logits shape")
                    probabilities = torch.sigmoid(logits).cpu().tolist()
                for row, values in zip(batch, probabilities):
                    if any(not math.isfinite(value) for value in values):
                        raise ValueError(f"{task}: model returned non-finite probabilities")
                    scores = dict(zip(labels, values))
                    row["tasks"][task] = {"labels": [label for label in labels if scores[label] >= thresholds[label]],
                                          "scores": scores}
        return results