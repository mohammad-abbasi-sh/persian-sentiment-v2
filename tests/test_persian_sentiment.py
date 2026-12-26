"""Tests for persian-sentiment-v2. Run: python3 -m unittest discover -s tests"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from persian_sentiment import (  # noqa: E402
    NaiveBayesSentiment,
    evaluate,
    features,
    load_csv,
    mark_negation,
    normalize,
    stratified_split,
    tokenize,
)
from persian_sentiment.bilstm import build_vocabulary, encode  # noqa: E402
from persian_sentiment.data import Example  # noqa: E402

SAMPLE = ROOT / "examples" / "sample_reviews.csv"


class TestNormalize(unittest.TestCase):
    def test_arabic_yeh_kaf_fold_to_persian(self):
        self.assertEqual(normalize("كيفيت عالي"), "کیفیت عالی")

    def test_digits_fold_to_ascii(self):
        self.assertEqual(normalize("۵ ستاره و ٣ روز"), "5 ستاره و 3 روز")

    def test_zwnj_keeps_token_together(self):
        self.assertIn("نمی‌شود", tokenize("اصلا نمی‌شود"))

    def test_punctuation_and_emphasis(self):
        self.assertEqual(normalize("عاااالی!!! بود..."), "عاالی بود")

    def test_stopwords_dropped_but_negators_kept(self):
        tokens = tokenize("این گوشی خوب نیست")
        self.assertNotIn("این", tokens)
        self.assertIn("نیست", tokens)
        self.assertIn("خوب", tokens)

    def test_negation_marks_previous_adjective(self):
        marked = mark_negation(["کیفیت", "خوب", "نیست"])
        self.assertIn("NEG_خوب", marked)

    def test_negation_marks_following_token(self):
        marked = mark_negation(["نه", "خوبه"])
        self.assertIn("NEG_خوبه", marked)

    def test_features_include_bigrams(self):
        feats = features("کیفیت عالی بود")
        self.assertIn("کیفیت عالی", feats)


class TestData(unittest.TestCase):
    def test_sample_dataset_loads_balanced(self):
        dataset = load_csv(SAMPLE)
        self.assertEqual(len(dataset), 264)
        self.assertEqual(
            dataset.label_counts(), {"negative": 132, "positive": 132}
        )
        self.assertEqual(dataset.skipped, 0)

    def test_bad_rows_are_skipped_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            path.write_text(
                "text,label\nخوب بود,positive\n,positive\nبد بود,unknown\n"
                "عالی بود,1\nافتضاح بود,0\n",
                encoding="utf-8",
            )
            dataset = load_csv(path)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset.skipped, 2)

    def test_missing_header_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            path.write_text("foo,bar\na,b\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_csv(path)

    def test_split_is_stratified_and_deterministic(self):
        dataset = load_csv(SAMPLE)
        train_a, test_a = stratified_split(dataset, seed=42)
        train_b, test_b = stratified_split(dataset, seed=42)
        self.assertEqual([e.text for e in test_a], [e.text for e in test_b])
        self.assertEqual(len(train_a) + len(test_a), 264)
        test_labels = [e.label for e in test_a]
        self.assertEqual(test_labels.count("positive"), 33)
        self.assertEqual(test_labels.count("negative"), 33)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_csv(SAMPLE)
        cls.model = NaiveBayesSentiment().fit(cls.dataset.examples)

    def test_clear_positive_and_negative(self):
        self.assertEqual(
            self.model.predict("این گوشی فوق‌العاده است، خیلی راضی‌ام"),
            "positive",
        )
        self.assertEqual(
            self.model.predict("کیفیتش افتضاح بود و زود خراب شد"), "negative"
        )

    def test_negation_flips_adjective(self):
        self.assertEqual(self.model.predict("کیفیتش خوب نیست"), "negative")

    def test_probabilities_sum_to_one(self):
        proba = self.model.predict_proba("ارسال سریع و بسته‌بندی تمیز بود")
        self.assertAlmostEqual(sum(proba.values()), 1.0, places=3)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.model.save(path)
            loaded = NaiveBayesSentiment.load(path)
        text = "از خریدم پشیمونم، اصلا راضی نیستم"
        self.assertEqual(loaded.predict(text), self.model.predict(text))
        self.assertEqual(loaded.vocabulary, self.model.vocabulary)

    def test_fit_requires_both_labels(self):
        with self.assertRaises(ValueError):
            NaiveBayesSentiment().fit([Example("خوب", "positive")])

    def test_top_features_are_sentiment_words(self):
        top_pos = [f for f, _ in self.model.top_features("positive", n=15)]
        self.assertTrue(any("عالی" in f or "راضی" in f for f in top_pos))

    def test_held_out_accuracy_on_sample(self):
        # The sample set is small and authored; this guards the pipeline,
        # it is not a benchmark claim. The real number is in the README.
        train_rows, test_rows = stratified_split(self.dataset, seed=42)
        probe = NaiveBayesSentiment().fit(train_rows)
        metrics = evaluate(
            [e.label for e in test_rows], [probe.predict(e.text) for e in test_rows]
        )
        self.assertGreaterEqual(metrics["accuracy"], 0.75)


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        metrics = evaluate(
            ["positive", "negative"], ["positive", "negative"]
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)

    def test_confusion_matrix_counts(self):
        metrics = evaluate(
            ["positive", "positive", "negative"],
            ["positive", "negative", "negative"],
        )
        self.assertEqual(metrics["confusion"]["positive"]["negative"], 1)
        self.assertEqual(metrics["per_label"]["positive"]["recall"], 0.5)


class TestBiLSTMHelpers(unittest.TestCase):
    """Vocab/encoding run without TensorFlow; only build_model needs it."""

    def test_vocabulary_reserves_pad_and_unk(self):
        vocab = build_vocabulary(load_csv(SAMPLE).examples)
        self.assertEqual(vocab["<pad>"], 0)
        self.assertEqual(vocab["<unk>"], 1)
        self.assertGreater(len(vocab), 50)

    def test_encode_pads_to_max_len(self):
        vocab = build_vocabulary(load_csv(SAMPLE).examples)
        ids = encode("کیفیت عالی بود", vocab, max_len=10)
        self.assertEqual(len(ids), 10)
        self.assertEqual(ids[:7], [0] * 7)

    def test_encode_unknown_word_maps_to_unk(self):
        vocab = build_vocabulary(load_csv(SAMPLE).examples)
        ids = encode("زززززز", vocab, max_len=4)
        self.assertEqual(ids[-1], 1)


if __name__ == "__main__":
    unittest.main()
