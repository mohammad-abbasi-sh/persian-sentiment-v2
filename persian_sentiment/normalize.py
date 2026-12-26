"""Persian text normalization for sentiment classification.

Zero-dependency and deterministic: the same input always produces the
same tokens, on any machine, with no model files to download.

The rules that matter most for Persian reviews:

* Arabic Yeh/Kaf (ي ك) fold to Persian Yeh/Kaf (ی ک), so a review typed
  on an Arabic keyboard matches one typed on a Persian keyboard.
* Arabic-Indic and Persian digits fold to ASCII digits.
* The zero-width non-joiner (نیم‌فاصله, U+200C) is kept *inside* tokens:
  «نمی‌شود» stays one token instead of splitting into «نمی» + «شود».
* Negation is marked, not dropped: a token right after a negator gets a
  ``NEG_`` prefix, so «خوب نیست» does not look like «خوب است» to the
  classifier. This is the single most useful trick for Persian reviews,
  where the negator usually follows the adjective.
"""

from __future__ import annotations

import re
import unicodedata

ZWNJ = "\u200c"

_CHAR_MAP = {
    "ي": "ی",  # Arabic Yeh -> Persian Yeh
    "ك": "ک",  # Arabic Kaf -> Persian Kaf
    "ة": "ه",  # Teh Marbuta -> Heh
    "ؤ": "و",
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
    "ٰ": "",   # superscript alef
    "ـ": "",   # tatweel / kashida
    "\u200d": ZWNJ,  # ZWJ -> ZWNJ (keyboards disagree; pick one)
}
# Arabic vowel marks (fatha, damma, kasra, shadda, sukun, tanwin...)
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670]")
# Persian + Arabic-Indic digits -> ASCII
_DIGITS = {ord(c): str(i % 10) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩")}
# Anything that is not a letter, digit, ZWNJ or whitespace separates tokens.
_SEPARATORS = re.compile(r"[^\w\u200c\s]+", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")
# Collapse 3+ repeated letters («عااالی» -> «عاالی»): emphasis, not meaning.
_REPEATED = re.compile(r"(.)\1{2,}")

#: Words that flip the polarity of what follows (or, in Persian word
#: order, of the adjective just before them — see mark_negation).
NEGATORS = frozenset(
    {
        "نه", "نیست", "نیستم", "نیستی", "نیستیم", "نیستید", "نیستند",
        "نبود", "نمی‌شود", "نمیشود", "نمی‌شه", "نمیشه", "نمی‌کنم",
        "نمی‌کنه", "نمی‌کند", "نمی‌تونم", "نمی‌توانم", "نداره", "ندارد",
        "ندارم", "نکرد", "نشد", "نمیاد", "نمی‌آید", "هرگز", "اصلا",
        "اصلاً", "بدون",
    }
)

#: High-frequency function words with no sentiment signal. Negators are
#: deliberately *not* in this list.
STOPWORDS = frozenset(
    {
        "و", "در", "به", "از", "که", "این", "آن", "را", "با", "برای",
        "است", "هست", "بود", "شد", "می‌شود", "میشه", "هم", "تا", "بر",
        "یا", "اگر", "اما", "ولی", "چون", "پس", "چه", "هر", "یک", "دو",
        "من", "تو", "او", "ما", "شما", "آنها", "اینکه", "روی", "زیر",
        "بعد", "قبل", "وقتی", "خیلی", "بسیار", "فقط", "دیگر", "دیگه",
        "همه", "چی", "چیه", "کی", "کجا", "چرا", "چطور",
    }
)


def normalize(text: str) -> str:
    """Fold a raw review into its canonical string form."""
    text = unicodedata.normalize("NFC", text or "")
    text = "".join(_CHAR_MAP.get(ch, ch) for ch in text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_DIGITS)
    text = _SEPARATORS.sub(" ", text)
    text = _REPEATED.sub(r"\1\1", text)
    return _WHITESPACE.sub(" ", text).strip()


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Normalize, split, and (optionally) drop stopwords.

    ZWNJ stays inside tokens; leading/trailing ZWNJ is trimmed.
    """
    tokens = []
    for raw in normalize(text).split(" "):
        token = raw.strip(ZWNJ)
        if not token:
            continue
        if drop_stopwords and token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def mark_negation(tokens: list[str]) -> list[str]:
    """Prefix sentiment-bearing neighbours of a negator with ``NEG_``.

    Persian puts the negator *after* the adjective («کیفیتش خوب نیست»),
    so the previous token is marked; it can also precede the verb
    («اصلاً راضی نیستم» / «نه خوبه»), so the next token is marked too.
    The negator itself is kept as a feature.
    """
    marked = list(tokens)
    for i, token in enumerate(tokens):
        if token in NEGATORS:
            if i > 0 and not marked[i - 1].startswith("NEG_"):
                marked[i - 1] = "NEG_" + marked[i - 1]
            if i + 1 < len(tokens) and not marked[i + 1].startswith("NEG_"):
                marked[i + 1] = "NEG_" + marked[i + 1]
    return marked


def features(text: str) -> list[str]:
    """Full feature extraction: tokens + negation marks + bigrams."""
    tokens = mark_negation(tokenize(text))
    bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    return tokens + bigrams
