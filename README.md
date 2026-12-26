# Persian Sentiment Analysis — v2

[🇮🇷 توضیحات فارسی](README-fa.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/core%20dependencies-0-brightgreen?style=flat-square)
![Tests](https://img.shields.io/badge/tests-24%20passing-brightgreen?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

Binary sentiment classification for Persian reviews — a clean rebuild of
[persian-sentiment-analysis](https://github.com/mohammad-abbasi-sh/persian-sentiment-analysis),
the Bidirectional LSTM project that reached **89–90% test accuracy on
23,000+ Digikala reviews** (that result is v1's, on v1's data).

v1 was one Colab script: Drive mount, notebook magics, training and
prediction tangled together, nothing importable, no tests. v2 keeps the
architecture and fixes the engineering:

| | v1 | v2 |
|---|---|---|
| Shape | one notebook script | importable package + separate `train.py` / `predict.py` |
| Runs without TensorFlow | no | **yes** — zero-dependency baseline |
| Baseline to beat | none | multinomial Naive Bayes, same split |
| Normalization | Hazm, inside the script | deterministic, tested, no downloads |
| Negation | not handled | `NEG_` marking («خوب نیست» ≠ «خوب») |
| Tests / CI | none originally | 24 unit tests + GitHub Actions |
| Model artifact | notebook state | readable JSON (baseline) / `.keras` + `vocab.json` (BiLSTM) |

## Quick start (no installs)

```bash
git clone https://github.com/mohammad-abbasi-sh/persian-sentiment-v2.git
cd persian-sentiment-v2

python3 train.py --csv examples/sample_reviews.csv --out model.json --eval
python3 predict.py --model model.json "این گوشی فوق‌العاده است و خیلی راضی‌ام"
# positive  (positive=0.99, negative=0.01)  این گوشی فوق‌العاده است و خیلی راضی‌ام

python3 predict.py --model model.json "کیفیتش خوب نیست و از خریدم پشیمونم"
# negative  (positive=0.02, negative=0.98)  کیفیتش خوب نیست و از خریدم پشیمونم
```

## Demo numbers — and what they do *not* mean

Real output on the bundled sample (full transcript:
[`examples/demo_output.txt`](examples/demo_output.txt)):

```text
loaded 264 rows (positive=132, negative=132, skipped=0)
held-out split: train=198 test=66 (seed=42)
accuracy   0.8636  (n=66)
macro F1   0.8636
vocabulary: 731 features (tokens + bigrams)
```

The sample is **synthetic demo data** (200 template-generated rows from
authored aspects/predicates + 64 hand-written reviews — see
[`examples/README.md`](examples/README.md)). The Digikala dataset from v1
is not redistributed here. So 86.36% proves the pipeline trains,
evaluates and predicts correctly; it is **not** a real-world accuracy
claim and is not comparable to v1's 89–90%. Bring your own
`text,label` CSV for a real number — the split is stratified and
deterministic, so your number will be reproducible.

## How it works

**Normalization** (`persian_sentiment/normalize.py`) — the part that
decides whether Persian models work at all:

- Arabic Yeh/Kaf (ي ك) fold to Persian Yeh/Kaf (ی ک); teh marbuta, hamza
  forms and tatweel are folded away; diacritics are stripped.
- Persian and Arabic-Indic digits fold to ASCII.
- The zero-width non-joiner (نیم‌فاصله) stays *inside* tokens:
  «نمی‌شود» is one token, not «نمی» + «شود».
- Emphasis repeats collapse («عاااالی» → «عاالی»).
- **Negation marking:** Persian puts the negator after the adjective
  («کیفیتش خوب نیست»), so neighbours of a negator get a `NEG_` prefix.
  Without this, «خوب نیست» looks positive to any bag-of-words model.

**Baseline** (`persian_sentiment/model.py`) — multinomial Naive Bayes
over tokens + negation marks + bigrams, Laplace smoothing, JSON
artifact, `top_features()` log-odds inspection so you can verify the
model learned sentiment words rather than dataset artefacts.

**BiLSTM** (`persian_sentiment/bilstm.py`) — the exact v1 architecture,
behind lazy imports so nothing else needs TensorFlow:

```text
Embedding(100) → Bidirectional LSTM(32) → GlobalMaxPooling
               → Dense(20, ReLU) → Dropout(0.3) → Softmax(2)
```

(100 was the best of {32, 100, 300} embedding dims in the v1
experiments. One v2 fix: `return_sequences=True`, so the pooling layer
pools over time as the original diagram intended.)

```bash
pip install -r requirements-bilstm.txt
python3 train.py --csv your_reviews.csv --bilstm --out-dir artifacts/
```

## Your own data

```csv
text,label
این گوشی فوق‌العاده است,positive
کیفیتش افتضاح بود,negative
```

`pos`/`neg`/`1`/`0`/«مثبت»/«منفی» labels are also accepted. Rows with
an empty text or unknown label are skipped and counted in the output,
never silently relabelled.

```bash
python3 train.py --csv your_reviews.csv --out model.json --eval
python3 predict.py --model model.json --stdin < new_reviews.txt
python3 predict.py --model model.json --json "ارسال سریع بود"
```

## Project structure

```text
persian-sentiment-v2/
├── persian_sentiment/
│   ├── normalize.py   # Persian normalization + negation marking
│   ├── data.py        # CSV loading, stratified deterministic split
│   ├── model.py       # Naive Bayes baseline (JSON artifact)
│   ├── metrics.py     # accuracy / P / R / F1 / confusion, no sklearn
│   └── bilstm.py      # v1 architecture, lazy TensorFlow import
├── train.py           # baseline or --bilstm
├── predict.py         # single text, --stdin, --json
├── examples/          # synthetic sample + verbatim demo output
├── tests/             # 24 unit tests, zero dependencies
├── requirements.txt          # core: nothing to install
└── requirements-bilstm.txt   # optional TensorFlow stack
```

## Tests

```bash
python3 -m unittest discover -s tests -v
# Ran 24 tests ... OK
```

CI runs the suite on Python 3.10 and 3.12, plus a train/predict smoke
test on the sample data.

## Roadmap

- ParsBERT fine-tuning head, benchmarked against the baseline on the
  same split (the comparison v1 never had)
- Aspect-level sentiment (battery / camera / delivery) on top of the
  same normalization layer
- A public, licensed Persian review dataset to replace the synthetic
  sample

## License

MIT — see [LICENSE](LICENSE).

---

*Week 10 of [12 weeks, 12 projects](https://github.com/mohammad-abbasi-sh) —
one real SEO × AI project every Saturday. v1:
[persian-sentiment-analysis](https://github.com/mohammad-abbasi-sh/persian-sentiment-analysis).*
