"""Evaluate frozen multilabel thresholds and descriptive metadata slices."""

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .calibration import _validate_inputs


def _summary(targets, predictions):
    """Compute aggregate metrics and empty-set counts for a nonempty slice."""
    # sklearn treats an (N, 1) indicator as binary; restrict averaging to the
    # positive class so its result has the same meaning as a multilabel column.
    classes = [1] if targets.shape[1] == 1 else list(range(targets.shape[1]))
    averages = {}
    for average in ("micro", "macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, predictions, labels=classes, average=average, zero_division=0
        )
        averages[average] = {
            "precision": float(precision), "recall": float(recall), "f1": float(f1)
        }
    no_positives = ~targets.any(axis=1)
    empty_output = ~predictions.any(axis=1)
    true_empty = int(no_positives.sum())
    predicted_empty = int(empty_output.sum())
    both_empty = int((no_positives & empty_output).sum())
    return {
        "count": int(len(targets)),
        "metrics": averages,
        "exact_match": float(accuracy_score(targets, predictions)),
        "empty_sets": {
            "no_positive_targets": true_empty,
            "empty_outputs": predicted_empty,
            "both_empty": both_empty,
            "false_positive_rows": true_empty - both_empty,
            "false_negative_rows": predicted_empty - both_empty,
            "empty_output_rate_given_no_positives": both_empty / true_empty if true_empty else None,
            "no_positive_rate_given_empty_output": both_empty / predicted_empty if predicted_empty else None,
        },
    }


def evaluate(probabilities, targets, labels: list[str], thresholds: dict,
             records=None) -> dict:
    """Evaluate frozen thresholds; never select or adjust them.

    Each threshold is inclusive (probability >= threshold). ``records``, when
    supplied, is an aligned sequence of mappings. Categorical slices cover
    edge_case, domain and template_family, including location_only when present.
    Boolean flags location_only, ner_error, location_removal_error,
    partial_location_removal and accidental_deletion are sliced when supplied;
    arbitrary additional Boolean flags can be provided in ``ner_error_flags``.
    Missing metadata is reported as '<missing>'. Scores use zero_division=0;
    count-zero conditional rates are null. Slice scores are descriptive only.
    """
    probabilities, targets, labels = _validate_inputs(probabilities, targets, labels)
    if not isinstance(thresholds, Mapping) or set(thresholds) != set(labels):
        raise ValueError("thresholds must map exactly the provided labels")
    try:
        values = np.asarray([thresholds[label] for label in labels], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("thresholds must be finite numbers in [0, 1]") from error
    if values.shape != (len(labels),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("thresholds must be finite numbers in [0, 1]")
    predictions = (probabilities >= values).astype(np.int8)
    result = _summary(targets, predictions)
    result["labels"] = labels
    result["thresholds"] = {label: float(values[index]) for index, label in enumerate(labels)}
    result["per_label"] = {}
    for index, label in enumerate(labels):
        actual = targets[:, index].astype(bool)
        predicted = predictions[:, index].astype(bool)
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, average="binary", zero_division=0
        )
        result["per_label"][label] = {
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "support": int(actual.sum()),
            "false_positives": int((~actual & predicted).sum()),
            "false_negatives": int((actual & ~predicted).sum()),
        }

    result["slices"] = {}
    if records is None:
        return result
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must contain one mapping per row")
    try:
        records = list(records)
    except TypeError as error:
        raise ValueError("records must contain one mapping per row") from error
    if len(records) != len(targets) or any(not isinstance(record, Mapping) for record in records):
        raise ValueError("records must contain one mapping per row")

    fields = ("edge_case", "domain", "template_family")
    flags = ("location_only", "ner_error", "location_removal_error",
             "partial_location_removal", "accidental_deletion")
    nested_flags = set()
    for record in records:
        nested = record.get("ner_error_flags")
        if nested is not None:
            if not isinstance(nested, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, bool)
                for key, value in nested.items()
            ):
                raise ValueError("ner_error_flags must map nonempty strings to booleans")
            nested_flags.update(nested)

    def add_slices(field, source, boolean=False):
        buckets = {}
        for index, value in enumerate(source):
            if value is None:
                key = "<missing>"
            elif boolean and isinstance(value, bool):
                key = str(value).lower()
            elif not boolean and isinstance(value, str) and value != "<missing>":
                key = value
            else:
                raise ValueError(f"invalid metadata value for {field}")
            buckets.setdefault(key, []).append(index)
        result["slices"][field] = {}
        for key, indices in sorted(buckets.items()):
            summary = _summary(targets[indices], predictions[indices])
            group_ids = [records[index].get("semantic_group_id") for index in indices]
            if all(isinstance(group, str) and group.strip() for group in group_ids):
                summary["group_count"] = len(set(group_ids))
            result["slices"][field][key] = summary

    for field in fields:
        if any(field in record for record in records):
            add_slices(field, [record.get(field) for record in records])
    for field in flags:
        if any(field in record for record in records):
            add_slices(field, [record.get(field) for record in records], boolean=True)
    for flag in sorted(nested_flags):
        add_slices(f"ner_error_flags.{flag}", [
            (record.get("ner_error_flags") or {}).get(flag) for record in records
        ], boolean=True)
    return result