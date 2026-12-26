"""The v1 architecture, kept — but as an importable, testable module.

v1 was a single Colab script: Drive mount, notebook magics, training and
prediction tangled together, and no way to import anything. v2 keeps the
exact architecture that reached 89-90% test accuracy on the 23,000+
Digikala reviews in v1 —

    Embedding -> Bidirectional LSTM (32) -> GlobalMaxPooling
              -> Dense (20, ReLU) -> Dropout -> Softmax (2)

— and isolates it behind lazy imports, so the rest of the package (and
the test suite, and CI) runs without TensorFlow installed. Install the
optional stack with ``pip install -r requirements-bilstm.txt``.

Nothing in this module runs at import time.
"""

from __future__ import annotations

from collections import Counter

from .data import LABELS, Example
from .normalize import tokenize

MAX_LEN = 100
EMBEDDING_DIM = 100  # best of {32, 100, 300} in the v1 experiments
LSTM_UNITS = 32
DENSE_UNITS = 20
DROPOUT = 0.3


def build_vocabulary(examples: list[Example], max_words: int = 20000) -> dict[str, int]:
    """Word -> index map (0 = padding, 1 = out-of-vocabulary)."""
    counts: Counter[str] = Counter()
    for ex in examples:
        counts.update(tokenize(ex.text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counts.most_common(max_words - 2):
        vocab[word] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    """Tokenize + map to ids + left-pad/truncate to ``max_len``."""
    ids = [vocab.get(token, 1) for token in tokenize(text)][:max_len]
    return [0] * (max_len - len(ids)) + ids


def label_index(label: str) -> int:
    return LABELS.index(label)


def build_model(vocab_size: int, max_len: int = MAX_LEN):
    """Build (but do not train) the v1 BiLSTM. Requires TensorFlow."""
    try:
        from tensorflow import keras
    except ImportError as exc:  # pragma: no cover - exercised by hand
        raise RuntimeError(
            "TensorFlow is not installed. Run "
            "`pip install -r requirements-bilstm.txt` to use the BiLSTM path, "
            "or use the zero-dependency Naive Bayes baseline (train.py)."
        ) from exc

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(max_len,)),
            keras.layers.Embedding(
                input_dim=vocab_size, output_dim=EMBEDDING_DIM, mask_zero=True
            ),
            # return_sequences=True so GlobalMaxPooling pools over time,
            # as the v1 architecture diagram always intended.
            keras.layers.Bidirectional(
                keras.layers.LSTM(LSTM_UNITS, return_sequences=True)
            ),
            keras.layers.GlobalMaxPooling1D(),
            keras.layers.Dense(DENSE_UNITS, activation="relu"),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(len(LABELS), activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
