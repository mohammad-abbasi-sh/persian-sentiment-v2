# Examples

## `sample_reviews.csv` — demo data, read this before quoting numbers

264 balanced rows (132 positive / 132 negative), authored for this
repository so the pipeline runs end to end with no downloads:

- **200 rows** generated from authored templates: 20 review aspects
  (کیفیت ساخت، باتری، ارسال، پشتیبانی، …) × 10 positive and 10 negative
  predicates, with a few authored tails.
- **64 rows** written by hand as ordinary short reviews.

This is **synthetic demo data**. It is not the Digikala dataset from
[v1](https://github.com/mohammad-abbasi-sh/persian-sentiment-analysis)
(23,000+ crawled reviews), which is not redistributed here. Accuracy on
this sample proves the pipeline works; it says nothing about accuracy
on real reviews. For a real number, point `train.py` at your own
`text,label` CSV.

## `demo_output.txt`

Verbatim output of the commands shown in it, run against this sample
on 2026-12-26: held-out accuracy 0.8636 on 66 rows (seed 42),
731 features, and three example predictions.
