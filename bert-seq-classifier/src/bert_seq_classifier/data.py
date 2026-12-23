"""Dependency-free multilabel dataset loading, partitioning and auditing.

Records retain every input field and their original order. Query isolation uses
exact string equality; it does not detect paraphrases or near duplicates.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import warnings

TASKS = ("listing_type", "listing_status", "amenities")
TASK_FIELDS = {task: f"{task}_annotation" for task in TASKS}
SPLITS = ("train", "validation", "test")
IDENTITY_FIELDS = ("id", "semantic_group_id", "spec_id", "query")
SLICE_FIELDS = ("domain", "edge_case", "template_family", "variant_style", "transforms")


def _validate_vocabulary(labels):
    if not isinstance(labels, dict):
        raise ValueError("labels must be a mapping of task names to label lists")
    for task in TASKS:
        values = labels.get(task)
        if not isinstance(values, list) or not values:
            raise ValueError(f"{task}: expected a nonempty label list")
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(f"{task}: labels must be nonempty strings")
        if len(set(values)) != len(values):
            raise ValueError(f"{task}: duplicate labels in vocabulary")


def _validate_record(record, labels, location):
    if not isinstance(record, dict):
        raise ValueError(f"{location}: expected a JSON object")
    for field in IDENTITY_FIELDS:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{location}: {field} must be a nonempty string")
    for task in TASKS:
        field = TASK_FIELDS[task]
        values = record.get(field)
        if not isinstance(values, list):
            raise ValueError(f"{location}: {field} must be a list")
        if any(not isinstance(value, str) for value in values):
            raise ValueError(f"{location}: {field} must contain only strings")
        if len(set(values)) != len(values):
            raise ValueError(f"{location}: duplicate labels in {field}")
        unknown = set(values) - labels[task]
        if unknown:
            raise ValueError(f"{location}: unknown labels in {field}: {sorted(unknown)}")


def load_split(path, labels):
    """Return validated JSONL records in file order, preserving all fields.

    ``labels`` maps each task name to its ordered vocabulary. Blank/malformed
    lines, invalid required fields, unknown or duplicate labels, and repeated
    IDs raise ValueError with file and line context. Empty label lists are valid.
    """
    _validate_vocabulary(labels)
    label_sets = {task: set(labels[task]) for task in TASKS}
    records, ids = [], set()
    path = Path(path)
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            location = f"{path}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON: {error.msg}") from error
            _validate_record(record, label_sets, location)
            if record["id"] in ids:
                raise ValueError(f"{location}: duplicate id {record['id']!r}")
            ids.add(record["id"])
            records.append(record)
    return records


def load_dataset(dataset_dir):
    """Return ``(splits, labels)`` from a directory of JSON and JSONL files.

    Task vocabularies retain allowed_labels.json order. IDs, semantic groups,
    specs, and exact query strings must not cross splits; group, spec, and query
    repetition inside a split is permitted. Invalid data raises ValueError.
    """
    dataset_dir = Path(dataset_dir)
    with (dataset_dir / "allowed_labels.json").open(encoding="utf-8") as source:
        try:
            raw_labels = json.load(source)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid allowed_labels.json: {error}") from error
    if not isinstance(raw_labels, dict):
        raise ValueError("allowed_labels.json must contain an object")
    labels = {task: raw_labels.get(task) for task in TASKS}
    _validate_vocabulary(labels)
    splits = {name: load_split(dataset_dir / f"{name}.jsonl", labels) for name in SPLITS}
    owners = {field: {} for field in IDENTITY_FIELDS}
    for name, records in splits.items():
        for record in records:
            for field in IDENTITY_FIELDS:
                value = record[field]
                previous = owners[field].setdefault(value, name)
                if previous != name:
                    raise ValueError(
                        f"{field} {value!r} crosses splits {previous!r} and {name!r}"
                    )
    return splits, labels


def multi_hot(values, labels):
    """Encode labels as floats in vocabulary order; reject unknown labels.

    Empty values produce all zeros. Duplicate input values are idempotent, but
    duplicate or invalid vocabulary entries are rejected as ambiguous.
    """
    if not isinstance(labels, (list, tuple)) or any(
        not isinstance(label, str) or not label.strip() for label in labels
    ):
        raise ValueError("labels must be a sequence of nonempty strings")
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate labels in vocabulary")
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(value, str) for value in values
    ):
        raise ValueError("values must be a sequence of strings")
    selected = set(values)
    unknown = selected - set(labels)
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")
    return [float(label in selected) for label in labels]


def split_validation(records, seed=42):
    """Return ``(selection, calibration)`` as deterministic, disjoint lists.

    Semantic groups linked by a shared spec or exact query are joined, shuffled,
    greedily balanced by row count, then equal-size components are swapped when
    this improves label coverage. Records remain in input order. This heuristic
    does not guarantee perfect balance or coverage; missing labels produce
    warnings. Fewer than two components raises ValueError. Input must be valid.
    """
    if not records:
        raise ValueError("at least two independent groups are required")
    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        parent[find(first)] = find(second)

    seen = {field: {} for field in ("semantic_group_id", "spec_id", "query")}
    for index, record in enumerate(records):
        for field in seen:
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"record {index}: {field} must be a nonempty string")
            if value in seen[field]:
                union(index, seen[field][value])
            else:
                seen[field][value] = index

    components = defaultdict(list)
    for index in range(len(records)):
        components[find(index)].append(index)
    groups = list(components.values())
    if len(groups) < 2:
        raise ValueError("at least two independent groups are required")

    group_labels = []
    for group in groups:
        present = set()
        for index in group:
            for task in TASKS:
                values = records[index].get(TASK_FIELDS[task])
                if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
                    raise ValueError(f"record {index}: {TASK_FIELDS[task]} must be a list of strings")
                present.update((task, value) for value in values)
        group_labels.append(present)
    support = Counter(label for group in group_labels for label in group)

    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda i: -len(groups[i]))  # stable sort retains random ties
    assignments = [set(), set()]
    sizes = [0, 0]
    label_counts = [Counter(), Counter()]
    group_sides = [[], []]
    for position, group_index in enumerate(order):
        group = groups[group_index]
        if position < 2:
            side = position
        elif sizes[0] != sizes[1]:
            side = 0 if sizes[0] < sizes[1] else 1
        else:
            costs = [sum(label_counts[side][label] / support[label] for label in group_labels[group_index])
                     for side in (0, 1)]
            side = 0 if costs[0] <= costs[1] else 1
        assignments[side].update(group)
        sizes[side] += len(group)
        label_counts[side].update(group_labels[group_index])
        group_sides[side].append(group_index)
    # Improve coverage for labels with multiple independent components without
    # changing subset sizes. Every accepted swap strictly decreases the number
    # of missing eligible labels, so the search always terminates.
    while True:
        best, best_gain = None, 0
        for left in group_sides[0]:
            for right in group_sides[1]:
                if len(groups[left]) != len(groups[right]):
                    continue
                left_labels, right_labels = group_labels[left], group_labels[right]
                gain = 0
                for label in left_labels ^ right_labels:
                    if support[label] < 2:
                        continue
                    a, b = label_counts[0][label], label_counts[1][label]
                    delta = int(label in right_labels) - int(label in left_labels)
                    gain += int(a == 0) + int(b == 0) - int(a + delta == 0) - int(b - delta == 0)
                if gain > best_gain:
                    best, best_gain = (left, right), gain
        if best is None:
            break
        left, right = best
        assignments[0].difference_update(groups[left])
        assignments[0].update(groups[right])
        assignments[1].difference_update(groups[right])
        assignments[1].update(groups[left])
        for side, removed, added in ((0, left, right), (1, right, left)):
            label_counts[side].subtract(group_labels[removed])
            label_counts[side].update(group_labels[added])
            group_sides[side].remove(removed)
            group_sides[side].append(added)
    for side, name in enumerate(("selection", "calibration")):
        missing = sorted(label for label in support if not label_counts[side][label])
        if missing:
            warnings.warn(
                f"{name} missing {len(missing)} validation labels: "
                + ", ".join(f"{task}:{label}" for task, label in missing)
                + "; labels in only one independent component cannot cover both subsets",
                UserWarning,
                stacklevel=2,
            )
    return tuple([record for index, record in enumerate(records) if index in side]
                 for side in assignments)


def audit(splits, labels):
    """Return JSON-serializable descriptive counts for each supplied split.

    Each split contains ``rows``, ``groups``, task counts, and metadata slices.
    A positive row has at least one task label; a positive group has at least
    one positive row. Per-label group support counts distinct groups containing
    that label; group negatives are groups with no positive row for that label.
    Slice values include missing/null as None; list-valued transforms count each
    distinct transform once per row. Empty transform lists form no slice.
    Assumes records and vocabularies have already passed dataset validation.
    """
    _validate_vocabulary(labels)
    result = {}
    for name, records in splits.items():
        all_groups = {record["semantic_group_id"] for record in records}
        tasks = {}
        for task in TASKS:
            field = TASK_FIELDS[task]
            positives = sum(bool(record[field]) for record in records)
            positive_groups = {record["semantic_group_id"] for record in records if record[field]}
            row_support = Counter(label for record in records for label in set(record[field]))
            groups_by_label = defaultdict(set)
            for record in records:
                for label in record[field]:
                    groups_by_label[label].add(record["semantic_group_id"])
            tasks[task] = {
                "positive_rows": positives,
                "negative_rows": len(records) - positives,
                "positive_groups": len(positive_groups),
                "negative_groups": len(all_groups - positive_groups),
                "labels_per_row": dict(sorted(Counter(len(record[field]) for record in records).items())),
                "labels": {
                    label: {
                        "positive_rows": row_support[label],
                        "negative_rows": len(records) - row_support[label],
                        "positive_groups": len(groups_by_label[label]),
                        "negative_groups": len(all_groups - groups_by_label[label]),
                    }
                    for label in labels[task]
                },
            }
        slices = {}
        for field in SLICE_FIELDS:
            counts, groups = Counter(), defaultdict(set)
            for record in records:
                value = record.get(field)
                values = set(value) if field == "transforms" and isinstance(value, list) else {value}
                for item in values:
                    counts[item] += 1
                    groups[item].add(record["semantic_group_id"])
            slices[field] = [
                {"value": value, "rows": counts[value], "groups": len(groups[value])}
                for value in sorted(counts, key=lambda value: (value is not None, str(value)))
            ]
        result[name] = {"rows": len(records), "groups": len(all_groups), "tasks": tasks, "slices": slices}
    return result