#!/usr/bin/env python3
"""Predict sentiment for Persian text with a trained baseline model.

    python3 predict.py --model model.json "این گوشی فوق‌العاده است"
    python3 predict.py --model model.json --stdin < reviews.txt
    python3 predict.py --model model.json --json "کیفیتش خوب نیست"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from persian_sentiment import NaiveBayesSentiment  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text", nargs="*", help="text to classify")
    parser.add_argument("--model", default="model.json",
                        help="model file from train.py (default: model.json)")
    parser.add_argument("--stdin", action="store_true",
                        help="read one review per line from stdin")
    parser.add_argument("--json", action="store_true",
                        help="emit JSON instead of plain text")
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"model not found: {model_path}\n"
              f"train one first:  python3 train.py --csv "
              f"examples/sample_reviews.csv --out {args.model}",
              file=sys.stderr)
        return 1
    model = NaiveBayesSentiment.load(model_path)

    if args.stdin:
        texts = [line.strip() for line in sys.stdin if line.strip()]
    elif args.text:
        texts = [" ".join(args.text)]
    else:
        parser.error("give a text argument or --stdin")
        return 2

    for text in texts:
        label = model.predict(text)
        proba = model.predict_proba(text)
        if args.json:
            print(json.dumps(
                {"text": text, "label": label, "probabilities": proba},
                ensure_ascii=False,
            ))
        else:
            print(f"{label}  (positive={proba['positive']:.2f}, "
                  f"negative={proba['negative']:.2f})  {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
