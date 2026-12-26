"""Dataset loading and splitting.

Expected CSV shape (the same shape the v1 Digikala export used)::

    text,label
    این گوشی فوق‌العاده است,positive
    کیفیتش افتضاح بود,negative

Labels are ``positive`` / ``negative`` (``pos``/``neg``/``1``/``0`` are
also accepted and folded). Rows with an empty text or an unknown label
are skipped and counted, never silently relabelled.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

LABELS = ("negative", "positive")
_LABEL_ALIASES = {
    "positive": "positive", "pos": "positive", "1": "positive",
    "مثبت": "positive",
    "negative": "negative", "neg": "negative", "0": "negative",
    "منفی": "negative",
}


@dataclass(frozen=True)
class Example:
    text: str
    label: str


@dataclass
class Dataset:
    examples: list[Example]
    skipped: int = 0

    def __len__(self) -> int:
        return len(self.examples)

    def label_counts(self) -> dict[str, int]:
        counts = {label: 0 for label in LABELS}
        for ex in self.examples:
            counts[ex.label] += 1
        return counts


def load_csv(path: str | Path) -> Dataset:
    """Load a ``text,label`` CSV (UTF-8, BOM tolerated)."""
    examples: list[Example] = []
    skipped = 0
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not {"text", "label"} <= {
            (name or "").strip() for name in reader.fieldnames
        }:
            raise ValueError(
                f"{path}: expected a header row with 'text' and 'label' columns"
            )
        for row in reader:
            text = (row.get("text") or "").strip()
            label = _LABEL_ALIASES.get((row.get("label") or "").strip().lower())
            if not text or label is None:
                skipped += 1
                continue
            examples.append(Example(text=text, label=label))
    if not examples:
        raise ValueError(f"{path}: no usable rows found")
    return Dataset(examples=examples, skipped=skipped)


def stratified_split(
    dataset: Dataset, test_ratio: float = 0.25, seed: int = 42
) -> tuple[list[Example], list[Example]]:
    """Deterministic stratified split: each label keeps its share.

    Same seed + same data = same split, on every machine. That is what
    makes the numbers in the README reproducible.
    """
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    rng = random.Random(seed)
    train: list[Example] = []
    test: list[Example] = []
    for label in LABELS:
        bucket = [ex for ex in dataset.examples if ex.label == label]
        rng.shuffle(bucket)
        n_test = max(1, round(len(bucket) * test_ratio)) if len(bucket) > 1 else 0
        test.extend(bucket[:n_test])
        train.extend(bucket[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
