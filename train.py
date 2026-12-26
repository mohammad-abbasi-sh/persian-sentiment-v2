#!/usr/bin/env python3
"""Train a Persian sentiment model.

Baseline (zero dependencies, always works)::

    python3 train.py --csv examples/sample_reviews.csv --out model.json

With a held-out evaluation on a deterministic stratified split::

    python3 train.py --csv data/reviews.csv --out model.json --eval

BiLSTM (the v1 architecture; needs requirements-bilstm.txt)::

    python3 train.py --csv data/reviews.csv --bilstm --out-dir artifacts/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from persian_sentiment import (  # noqa: E402
    NaiveBayesSentiment,
    evaluate,
    format_report,
    load_csv,
    stratified_split,
)


def train_baseline(csv_path: str, out_path: str, do_eval: bool, seed: int) -> int:
    dataset = load_csv(csv_path)
    counts = dataset.label_counts()
    print(
        f"loaded {len(dataset)} rows from {csv_path} "
        f"(positive={counts['positive']}, negative={counts['negative']}, "
        f"skipped={dataset.skipped})"
    )

    if do_eval:
        train_rows, test_rows = stratified_split(dataset, seed=seed)
        probe = NaiveBayesSentiment().fit(train_rows)
        metrics = evaluate(
            [ex.label for ex in test_rows],
            [probe.predict(ex.text) for ex in test_rows],
        )
        print(f"\nheld-out split: train={len(train_rows)} test={len(test_rows)} "
              f"(seed={seed})")
        print(format_report(metrics))

    model = NaiveBayesSentiment().fit(dataset.examples)
    model.save(out_path)
    print(f"\nmodel trained on all {len(dataset)} rows -> {out_path}")
    print(f"vocabulary: {len(model.vocabulary)} features (tokens + bigrams)")
    for label in ("positive", "negative"):
        top = ", ".join(feat for feat, _ in model.top_features(label, n=8))
        print(f"top {label} features: {top}")
    return 0


def train_bilstm(csv_path: str, out_dir: str, epochs: int, seed: int) -> int:
    """Train the v1 BiLSTM. Imported lazily: TensorFlow is optional."""
    from persian_sentiment.bilstm import build_model, build_vocabulary, encode, label_index

    dataset = load_csv(csv_path)
    train_rows, test_rows = stratified_split(dataset, seed=seed)
    vocab = build_vocabulary(train_rows)
    print(f"rows: train={len(train_rows)} test={len(test_rows)} vocab={len(vocab)}")

    try:
        import numpy as np
    except ImportError:
        print("numpy is required for the BiLSTM path "
              "(pip install -r requirements-bilstm.txt)", file=sys.stderr)
        return 1

    x_train = np.array([encode(ex.text, vocab) for ex in train_rows])
    y_train = np.array([label_index(ex.label) for ex in train_rows])
    x_test = np.array([encode(ex.text, vocab) for ex in test_rows])
    y_test = np.array([label_index(ex.label) for ex in test_rows])

    try:
        model = build_model(vocab_size=len(vocab))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    model.fit(x_train, y_train, epochs=epochs, batch_size=32,
              validation_data=(x_test, y_test), verbose=2)
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"test loss={loss:.4f} accuracy={accuracy:.4f}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "bilstm.keras")
    (out / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved {out / 'bilstm.keras'} and {out / 'vocab.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", required=True, help="text,label CSV file")
    parser.add_argument("--out", default="model.json",
                        help="baseline model output path (default: model.json)")
    parser.add_argument("--eval", action="store_true",
                        help="report held-out metrics before final training")
    parser.add_argument("--seed", type=int, default=42,
                        help="split seed (default: 42)")
    parser.add_argument("--bilstm", action="store_true",
                        help="train the BiLSTM instead of the baseline")
    parser.add_argument("--out-dir", default="artifacts",
                        help="BiLSTM artifact directory (default: artifacts/)")
    parser.add_argument("--epochs", type=int, default=10,
                        help="BiLSTM epochs (default: 10)")
    args = parser.parse_args(argv)

    if args.bilstm:
        return train_bilstm(args.csv, args.out_dir, args.epochs, args.seed)
    return train_baseline(args.csv, args.out, args.eval, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
