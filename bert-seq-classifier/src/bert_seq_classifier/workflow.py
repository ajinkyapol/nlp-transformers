"""Notebook-friendly steps for preparation, training, calibration and testing.

Each run directory is immutable with respect to the source data and NER
fingerprint. The test set is evaluated only by the explicit final_test step.
"""

import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .calibration import calibrate
from .data import TASKS, audit, load_dataset, multi_hot, split_validation
from .evaluation import evaluate
from .ner_preprocessing import LocationRemover, _atomic_write, preprocess_records
from .train import DEFAULT_MODEL, _device, predict_probabilities, train_task

_SPLITS = ("train", "selection", "calibration", "test")


def _digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_splits(splits, manifest):
    """Check every split before any training, calibration, or test operation."""
    if not isinstance(splits, dict) or set(splits) != set(_SPLITS):
        raise ValueError("Exactly the four prepared splits are required")
    ids, hashes = manifest.get("split_ids"), manifest.get("processed_hashes")
    if (not isinstance(ids, dict) or set(ids) != set(_SPLITS)
            or not isinstance(hashes, dict) or set(hashes) != set(_SPLITS)):
        raise ValueError("Preparation is incomplete; rerun prepare")
    for name in _SPLITS:
        rows = splits[name]
        if not isinstance(rows, list) or any(not isinstance(row, dict) or "id" not in row for row in rows):
            raise ValueError(f"Invalid records in {name} split")
        if [row["id"] for row in rows] != ids[name]:
            raise ValueError(f"Split IDs or order changed: {name}")
        if _digest(rows) != hashes[name]:
            raise ValueError(f"Processed records changed: {name}")


def _manifest_for_splits(run_dir, splits):
    try:
        with (Path(run_dir) / "manifest.json").open(encoding="utf-8") as file:
            manifest = json.load(file)
    except FileNotFoundError as error:
        raise ValueError("Preparation is incomplete; rerun prepare") from error
    if not isinstance(manifest, dict):
        raise ValueError("Invalid run manifest")
    _validate_splits(splits, manifest)
    labels = manifest.get("labels")
    if not isinstance(labels, dict) or set(labels) != set(TASKS):
        raise ValueError("Preparation is incomplete; rerun prepare")
    return manifest


def _processed_input_audit(splits):
    """Describe exact transformed-text collisions, including empty strings."""
    by_text = defaultdict(list)
    for name in _SPLITS:
        for row in splits[name]:
            text = row.get("input_text")
            if not isinstance(text, str):
                raise ValueError(f"{name} input_text must be a string")
            by_text[text].append((name, row))

    overlaps = {}
    for left, right in combinations(_SPLITS, 2):
        matching = [entries for entries in by_text.values()
                    if any(name == left for name, _ in entries)
                    and any(name == right for name, _ in entries)]
        overlaps[f"{left}__{right}"] = {
            "distinct_input_texts": len(matching),
            "rows": {name: sum(entry_name == name for entries in matching
                               for entry_name, _ in entries) for name in (left, right)},
        }

    collisions = []
    for text, entries in sorted(by_text.items()):
        names = {name for name, _ in entries}
        conflicts = [task for task in TASKS if len({
            tuple(sorted(set(row[f"{task}_annotation"]))) for _, row in entries
        }) > 1]
        if len(names) > 1 or conflicts:
            collisions.append({
                "input_text": text,
                "splits": sorted(names),
                "conflicting_tasks": conflicts,
                "records": [{"split": name, "id": row["id"],
                             "targets": {task: sorted(set(row[f"{task}_annotation"]))
                                         for task in TASKS}}
                            for name, row in entries],
            })
    train_texts = {row["input_text"] for row in splits["train"]}
    seen = [row for row in splits["test"] if row["input_text"] in train_texts]
    return {
        "split_pairs": overlaps,
        "conflicting_input_texts": sum(bool(item["conflicting_tasks"]) for item in collisions),
        "conflicting_input_texts_by_task": {
            task: sum(task in item["conflicting_tasks"] for item in collisions) for task in TASKS
        },
        "test_seen_in_train": {"rows": len(seen), "total_rows": len(splits["test"]),
                               "ids": [row["id"] for row in seen]},
        "collisions": collisions,
    }


def _task_provenance(task, manifest):
    return {"task": task, "manifest_hash": _digest(manifest),
            "labels": manifest["labels"][task]}


def _validate_task_provenance(task, run_dir, manifest):
    try:
        with (Path(run_dir) / f"{task}.training_provenance.json").open(encoding="utf-8") as file:
            provenance = json.load(file)
    except FileNotFoundError as error:
        raise ValueError("Missing training provenance; cannot use saved task") from error
    if provenance != _task_provenance(task, manifest):
        raise ValueError("Training provenance does not match the prepared run")


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(dataset_dir, ner_checkpoint, run_dir, seed=42, batch_size=16, device=None):
    """Validate data, freeze group assignments, and cache predicted NER text.

    Reusing a run directory with changed source files, splits or NER weights is
    rejected; start a new directory instead. This function does not train.
    """
    dataset_dir, run_dir = Path(dataset_dir).resolve(), Path(run_dir).resolve()
    checkpoint = Path(ner_checkpoint).resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"NER checkpoint is not a local directory: {checkpoint}")
    splits, labels = load_dataset(dataset_dir)
    selection, calibration = split_validation(splits["validation"], seed=seed)
    assignments = {"train": splits["train"], "selection": selection,
                   "calibration": calibration, "test": splits["test"]}
    remover = LocationRemover(checkpoint, device=device)
    manifest = {
        "dataset_dir": str(dataset_dir), "ner_checkpoint": str(checkpoint),
        "ner_fingerprint": remover.fingerprint(),
        "ner_portable_fingerprint": remover.fingerprint(include_device=False), "seed": seed,
        "source_hashes": {name: _hash_file(dataset_dir / name) for name in
                          ("allowed_labels.json", "train.jsonl", "validation.jsonl", "test.jsonl")},
        "split_ids": {name: [row["id"] for row in rows] for name, rows in assignments.items()},
    }
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as file:
            previous = json.load(file)
        if (not isinstance(previous, dict)
                or any(previous.get(key) != value for key, value in manifest.items())
                or set(previous) - (set(manifest) | {"labels", "processed_hashes"})
                or ("labels" in previous and previous["labels"] != labels)):
            raise ValueError("Run provenance changed; use a new run directory")
    else:
        previous = {**manifest, "labels": labels}
        _atomic_write(manifest_path, previous)
    processed = {name: preprocess_records(rows, remover, run_dir / "cache" / f"{name}.json", batch_size)
                 for name, rows in assignments.items()}
    manifest["labels"] = labels
    manifest["processed_hashes"] = {name: _digest(processed[name]) for name in _SPLITS}
    _validate_splits(processed, manifest)
    if previous is not None and "processed_hashes" in previous and previous != manifest:
        raise ValueError("Processed records changed; use a new run directory")
    _write(run_dir / "data_audit.json", audit(processed, labels))
    _write(run_dir / "processed_input_audit.json", _processed_input_audit(processed))
    # Commit only after preprocessing and both audits succeed. Old incomplete
    # manifests are safe to finish; a failed retry cannot destroy a completed one.
    _atomic_write(manifest_path, manifest)
    return processed, labels, manifest


def _load_task(run_dir, task, device):
    task_dir = Path(run_dir) / task
    with (task_dir / "task_config.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata["task"] != task:
        raise ValueError("Saved task metadata does not match the task")
    model_path = task_dir / "final_model"
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
    labels = metadata["labels"]
    if model.config.num_labels != len(labels) or any(model.config.id2label.get(i) != label for i, label in enumerate(labels)):
        raise ValueError("Saved model label mapping does not match metadata")
    return metadata, model, tokenizer, str(_device(device))


def fit_and_calibrate(task, labels, splits, run_dir, model_name=DEFAULT_MODEL, config=None):
    """Train one fresh task and calibrate using only the calibration subset."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    manifest = _manifest_for_splits(run_dir, splits)
    if labels != manifest.get("labels"):
        raise ValueError("Labels do not match the prepared run")
    provenance_path = Path(run_dir) / f"{task}.training_provenance.json"
    if provenance_path.exists():
        _validate_task_provenance(task, run_dir, manifest)
    else:
        if (Path(run_dir) / task).exists():
            raise ValueError("Existing task has no training provenance")
        _atomic_write(provenance_path, _task_provenance(task, manifest))
    result = train_task(task, labels[task], splits["train"], splits["selection"],
                        run_dir, model_name=model_name, config=config)
    thresholds = calibrate_task(task, splits, run_dir, device=result["config"]["device"])
    return {"training": result, "calibration": thresholds}


def calibrate_task(task, splits, run_dir, device="auto"):
    """Resume calibration of a completed, provenance-bound training task."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    manifest = _manifest_for_splits(run_dir, splits)
    _validate_task_provenance(task, run_dir, manifest)
    metadata, model, tokenizer, device = _load_task(run_dir, task, device)
    labels, settings = metadata["labels"], metadata["config"]
    if labels != manifest["labels"][task]:
        raise ValueError("Saved model labels do not match the prepared run")
    rows = splits["calibration"]
    probabilities = predict_probabilities(model, tokenizer, rows, settings["batch_size"],
                                          settings["max_length"], device)
    targets = np.asarray([multi_hot(row[f"{task}_annotation"], labels) for row in rows])
    thresholds = calibrate(probabilities, targets, [row["semantic_group_id"] for row in rows],
                           labels, task)
    thresholds["manifest_hash"] = _digest(manifest)
    task_dir = Path(run_dir) / task
    _write(task_dir / "calibration_metrics.json", evaluate(probabilities, targets, labels, thresholds["thresholds"], rows))
    _atomic_write(task_dir / "thresholds.json", thresholds)
    return thresholds


def final_test(task, splits, run_dir, device="auto"):
    """Evaluate frozen artifacts on the complete held-out test split once decided."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    manifest = _manifest_for_splits(run_dir, splits)
    _validate_task_provenance(task, run_dir, manifest)
    metadata, model, tokenizer, device = _load_task(run_dir, task, device)
    task_dir = Path(run_dir) / task
    with (task_dir / "thresholds.json").open(encoding="utf-8") as file:
        calibration = json.load(file)
    labels, settings, rows = metadata["labels"], metadata["config"], splits["test"]
    if (labels != manifest["labels"][task] or calibration["task"] != task
            or calibration["labels"] != labels or calibration.get("manifest_hash") != _digest(manifest)):
        raise ValueError("Thresholds do not match model labels")
    probabilities = predict_probabilities(model, tokenizer, rows, settings["batch_size"], settings["max_length"], device)
    targets = np.asarray([multi_hot(row[f"{task}_annotation"], labels) for row in rows])
    train_texts = {row["input_text"] for row in splits["train"]}
    evaluation_rows = []
    for row in rows:
        seen = row["input_text"] in train_texts
        flags = row.get("ner_error_flags")
        if flags is not None and not isinstance(flags, dict):
            raise ValueError("ner_error_flags must map nonempty strings to booleans")
        evaluation_rows.append({**row, "seen_in_train": seen,
                                "ner_error_flags": {**(flags or {}), "seen_in_train": seen}})
    metrics = evaluate(probabilities, targets, labels, calibration["thresholds"], evaluation_rows)
    _write(task_dir / "test_metrics.json", metrics)
    return metrics