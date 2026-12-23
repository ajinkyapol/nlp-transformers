"""Train independent multilabel sequence classifiers without a Trainer dependency.

Only the supplied training and validation records are used. Empty input text is
valid (for example after location removal). Each run requires a fresh task folder.
"""

import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import TASKS, multi_hot


DEFAULT_MODEL = "distilbert/distilbert-base-uncased"
DEFAULT_CONFIG = {
    "learning_rate": 2e-5,
    "batch_size": 8,
    "max_epochs": 10,
    "patience": 3,
    "seed": 42,
    "max_length": 128,
    "device": "auto",
}


def _positive_int(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _config(config):
    if config is not None and not isinstance(config, dict):
        raise ValueError("config must be a dictionary")
    settings = DEFAULT_CONFIG.copy()
    if config:
        unknown = set(config) - set(settings)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        settings.update(config)
    for key in ("batch_size", "max_epochs", "patience", "max_length"):
        _positive_int(settings[key], key)
    seed = settings["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    rate = settings["learning_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate must be a finite positive number")
    settings["learning_rate"] = float(rate)
    if settings["device"] not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda, or mps")
    return settings


def _device(name):
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if mps_available else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if name == "mps" and not mps_available:
        raise ValueError("MPS is not available")
    return torch.device(name)


def _texts(records, name, allow_empty=False):
    if not isinstance(records, (list, tuple)) or (not records and not allow_empty):
        raise ValueError(f"{name} must be a {'sequence' if allow_empty else 'nonempty sequence'} of records")
    texts = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("input_text"), str):
            raise ValueError(f"{name}[{index}].input_text must be a string")
        texts.append(record["input_text"])
    return texts


def _targets(records, task, labels, name):
    field = f"{task}_annotation"
    result = []
    for index, record in enumerate(records):
        values = record.get(field)
        if not isinstance(values, list):
            raise ValueError(f"{name}[{index}].{field} must be a list")
        try:
            result.append(multi_hot(values, labels))
        except ValueError as error:
            raise ValueError(f"{name}[{index}].{field}: {error}") from error
        if len(set(values)) != len(values):
            raise ValueError(f"{name}[{index}].{field} contains duplicate labels")
    return result


def _check_length(tokenizer, model, max_length):
    _positive_int(max_length, "max_length")
    if max_length < tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError("max_length is smaller than the required special tokens")
    limits = (getattr(tokenizer, "model_max_length", None),
              getattr(model.config, "max_position_embeddings", None))
    for limit in limits:
        if isinstance(limit, int) and not isinstance(limit, bool) and 0 < limit < 1_000_000_000 and max_length > limit:
            raise ValueError(f"max_length {max_length} exceeds model/tokenizer limit {limit}")


def _truncation(tokenizer, texts, batch_size, max_length):
    count = 0
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[start:start + batch_size], truncation=False, padding=False)
        count += sum(len(ids) > max_length for ids in encoded["input_ids"])
    return {"rows": len(texts), "truncated": count, "rate": count / len(texts)}


def _encode(tokenizer, texts, max_length, device):
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt")
    return {key: value.to(device) for key, value in encoded.items()}


def _evaluate(model, tokenizer, texts, targets, batch_size, max_length, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            inputs = _encode(tokenizer, batch_texts, max_length, device)
            inputs["labels"] = torch.tensor(targets[start:start + batch_size], dtype=torch.float32, device=device)
            loss = model(**inputs).loss.item()
            if not math.isfinite(loss):
                raise ValueError("non-finite validation loss")
            total += loss * len(batch_texts)
    return total / len(texts)


def train_task(task, labels, train_records, validation_records, output_dir,
               model_name=DEFAULT_MODEL, config=None):
    """Fit one task and return JSON-serializable run metadata.

    ``labels`` is the ordered vocabulary for this task; each record supplies a
    string ``input_text`` and a list ``<task>_annotation``. Artifacts are saved
    to ``output_dir/task/final_model``; ``output_dir/task`` must not exist.
    Config accepts the keys in DEFAULT_CONFIG. Validation loss selects the
    best checkpoint. The task directory also contains ``task_config.json``.
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ValueError("labels must be a nonempty ordered sequence")
    labels = list(labels)
    multi_hot([], labels)  # Validate the vocabulary even if every target is empty.
    settings = _config(config)
    train_texts = _texts(train_records, "train_records")
    validation_texts = _texts(validation_records, "validation_records")
    train_targets = _targets(train_records, task, labels, "train_records")
    validation_targets = _targets(validation_records, task, labels, "validation_records")
    device = _device(settings["device"])
    if not isinstance(model_name, (str, Path)) or not str(model_name):
        raise ValueError("model_name must be a model identifier or path")
    task_dir = Path(output_dir) / task
    model_dir = task_dir / "final_model"
    if task_dir.exists():
        raise FileExistsError(f"task output already exists: {task_dir}")

    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(str(model_name))
    label2id = {label: index for index, label in enumerate(labels)}
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_name), num_labels=len(labels), problem_type="multi_label_classification",
        label2id=label2id, id2label={index: label for label, index in label2id.items()},
    )
    _check_length(tokenizer, model, settings["max_length"])
    truncation = {
        "train": _truncation(tokenizer, train_texts, settings["batch_size"], settings["max_length"]),
        "validation": _truncation(tokenizer, validation_texts, settings["batch_size"], settings["max_length"]),
    }
    task_dir.mkdir(parents=True, exist_ok=False)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    generator = torch.Generator().manual_seed(seed)
    history = []
    best_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(train_texts), generator=generator).tolist()
        total_loss = 0.0
        for start in range(0, len(order), settings["batch_size"]):
            indices = order[start:start + settings["batch_size"]]
            inputs = _encode(tokenizer, [train_texts[i] for i in indices], settings["max_length"], device)
            inputs["labels"] = torch.tensor([train_targets[i] for i in indices], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            loss = model(**inputs).loss
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError("non-finite training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss_value * len(indices)
        validation_loss = _evaluate(model, tokenizer, validation_texts, validation_targets,
                                    settings["batch_size"], settings["max_length"], device)
        if not math.isfinite(validation_loss):
            raise ValueError("non-finite validation loss")
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_texts),
                        "validation_loss": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch, stale_epochs = validation_loss, epoch, 0
            model.save_pretrained(str(model_dir))
            tokenizer.save_pretrained(str(model_dir))
        else:
            stale_epochs += 1
            if stale_epochs >= settings["patience"]:
                break
    result = {
        "task": task, "labels": labels, "model_name": str(model_name),
        "task_dir": str(task_dir), "model_dir": str(model_dir), "config": settings, "device": str(device),
        "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "history": history, "truncation": truncation,
        "early_stopped": stale_epochs >= settings["patience"],
    }
    with (task_dir / "task_config.json").open("w", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def predict_probabilities(model, tokenizer, records, batch_size=8, max_length=128, device="cpu"):
    """Return sigmoid probabilities in record and model-label order as an N x C array.

    Records need only ``input_text``. The model is moved to ``device``; its
    original training/evaluation mode is restored after inference.
    """
    _positive_int(batch_size, "batch_size")
    texts = _texts(records, "records", allow_empty=True)
    _check_length(tokenizer, model, max_length)
    target_device = torch.device(device)
    model.to(target_device)
    was_training = model.training
    model.eval()
    try:
        batches = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                inputs = _encode(tokenizer, texts[start:start + batch_size], max_length, target_device)
                logits = model(**inputs).logits
                batches.append(torch.sigmoid(logits).cpu().numpy())
        if not batches:
            return np.empty((0, model.config.num_labels), dtype=np.float32)
        return np.concatenate(batches, axis=0)
    finally:
        model.train(was_training)