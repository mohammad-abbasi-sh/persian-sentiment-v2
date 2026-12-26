"""The always-runnable baseline: multinomial Naive Bayes.

Why a baseline next to the BiLSTM? Because it trains in milliseconds,
needs no GPU and no downloads, serializes to a readable JSON file, and
gives every future experiment (BiLSTM, ParsBERT, ...) a number it has
to beat on the *same* split. v1 never had that yardstick — it reported
one accuracy with nothing to compare it against.

Features are the normalized tokens + negation marks + bigrams from
:mod:`persian_sentiment.normalize`.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .data import LABELS, Example
from .normalize import features


class NaiveBayesSentiment:
    """Multinomial NB with Laplace smoothing over Persian features."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.class_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, Counter[str]] = {
            label: Counter() for label in LABELS
        }
        self.vocabulary: set[str] = set()

    # -- training -----------------------------------------------------
    def fit(self, examples: list[Example]) -> "NaiveBayesSentiment":
        if not examples:
            raise ValueError("cannot fit on an empty example list")
        seen = {ex.label for ex in examples}
        if seen != set(LABELS):
            raise ValueError(
                f"training data must contain both labels, got {sorted(seen)}"
            )
        for ex in examples:
            self.class_counts[ex.label] += 1
            feats = features(ex.text)
            self.feature_counts[ex.label].update(feats)
            self.vocabulary.update(feats)
        return self

    # -- inference ----------------------------------------------------
    def _log_scores(self, text: str) -> dict[str, float]:
        if not self.vocabulary:
            raise ValueError("model is not trained yet")
        feats = [f for f in features(text) if f in self.vocabulary]
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocabulary)
        scores: dict[str, float] = {}
        for label in LABELS:
            counts = self.feature_counts[label]
            denom = sum(counts.values()) + self.alpha * vocab_size
            score = math.log(self.class_counts[label] / total_docs)
            for feat in feats:
                score += math.log((counts[feat] + self.alpha) / denom)
            scores[label] = score
        return scores

    def predict_proba(self, text: str) -> dict[str, float]:
        """Posterior-ish probabilities (softmax over NB log scores)."""
        scores = self._log_scores(text)
        peak = max(scores.values())
        weights = {label: math.exp(s - peak) for label, s in scores.items()}
        total = sum(weights.values())
        return {label: round(w / total, 4) for label, w in weights.items()}

    def predict(self, text: str) -> str:
        scores = self._log_scores(text)
        return max(LABELS, key=lambda label: scores[label])

    def top_features(self, label: str, n: int = 10) -> list[tuple[str, float]]:
        """Features most indicative of ``label`` vs. the other class.

        Log-odds ratio — the quickest sanity check that the model
        learned sentiment words and not dataset artefacts.
        """
        if label not in LABELS:
            raise ValueError(f"unknown label: {label}")
        other = next(l for l in LABELS if l != label)
        mine, theirs = self.feature_counts[label], self.feature_counts[other]
        vocab_size = len(self.vocabulary)
        denom_mine = sum(mine.values()) + self.alpha * vocab_size
        denom_theirs = sum(theirs.values()) + self.alpha * vocab_size
        ranked = []
        for feat in self.vocabulary:
            log_odds = math.log((mine[feat] + self.alpha) / denom_mine) - math.log(
                (theirs[feat] + self.alpha) / denom_theirs
            )
            ranked.append((feat, round(log_odds, 3)))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:n]

    # -- persistence --------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "model": "multinomial-naive-bayes",
            "alpha": self.alpha,
            "labels": list(LABELS),
            "class_counts": dict(self.class_counts),
            "feature_counts": {
                label: dict(counts)
                for label, counts in self.feature_counts.items()
            },
            "vocabulary_size": len(self.vocabulary),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "NaiveBayesSentiment":
        if payload.get("model") != "multinomial-naive-bayes":
            raise ValueError("not a persian-sentiment-v2 Naive Bayes model file")
        model = cls(alpha=float(payload.get("alpha", 1.0)))
        model.class_counts = Counter(payload["class_counts"])
        model.feature_counts = defaultdict(
            Counter,
            {label: Counter(c) for label, c in payload["feature_counts"].items()},
        )
        for label in LABELS:
            model.feature_counts.setdefault(label, Counter())
            model.vocabulary.update(model.feature_counts[label])
        return model

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "NaiveBayesSentiment":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
