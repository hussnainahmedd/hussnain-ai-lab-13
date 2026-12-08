"""Task 1 (7 marks): sentiment classifier on your OWN corpus.

Write the cleaner, the tokenizer and the Naive Bayes classifier yourself.
The demo files in the lecture are reference only - do not copy them.

What this file must do (fill in every TODO):
  1. clean(text)     - lowercase, strip punctuation.
  2. tokenize(text)  - split cleaned text into words.
  3. NaiveBayes      - fit(rows), scores(text), predict(text).
                       score(class) = log P(class) + sum of log P(word | class)
                       Laplace smoothing (alpha) so an unseen word never gives
                       probability zero.
  4. split(rows)     - deterministic 80/20 train/test split (seed = roll no).
  5. accuracy(model, rows) - fraction of rows the model gets right.

main() then reports: baseline (always guessing the biggest class), train
accuracy, test accuracy, and five test errors with a reason each (you write
the reasons in the report after seeing which sentences it got wrong).

Run:  python Task1.py
"""

import math
import random
from collections import Counter

from my_corpus import POSITIVE, NEGATIVE

SEED = 242816  # your roll number, so the split is the same every run


def clean(text):
    """TODO: lowercase the text and strip punctuation. Return the cleaned text."""
    raise NotImplementedError("TODO: write clean() - lowercase + strip punctuation")


def tokenize(text):
    """TODO: return the list of words in the text (use clean() first)."""
    raise NotImplementedError("TODO: write tokenize() - split cleaned text into words")


class NaiveBayes:
    """Naive Bayes from scratch. One featurize function per model, so Task 2
    can reuse this class with bigrams and negation marking."""

    def __init__(self, alpha=1.0, featurize=None):
        self.alpha = alpha
        # featurize turns a text into a list of features; default is tokenize.
        self.featurize = featurize or tokenize

    def fit(self, rows):
        """TODO: count, for each class, how often each feature appears.
        Store: self.classes, self.word_counts {class: Counter},
        self.doc_counts {class: n}, self.vocab (set of features),
        self.totals {class: total feature count}, self.n (rows)."""
        raise NotImplementedError("TODO: write fit() - count features per class")

    def log_prob(self, word, cls):
        """TODO: log P(word | cls) with Laplace smoothing:
        (count(word in cls) + alpha) / (total(cls) + alpha * |vocab|)."""
        raise NotImplementedError("TODO: write log_prob() - smoothed log probability")

    def scores(self, text):
        """TODO: for each class, log P(class) + sum of log P(word | class)
        over the features of the text. Ignore features not in the vocabulary.
        Return {class: score}."""
        raise NotImplementedError("TODO: write scores() - log P(class) + sum log P(word|class)")

    def predict(self, text):
        """TODO: return the class with the highest score."""
        raise NotImplementedError("TODO: write predict() - argmax of scores()")


def split(rows, test_frac=0.2, seed=SEED):
    """TODO: shuffle a copy of rows with random.Random(seed) and return
    (train_rows, test_rows) with test_frac held out."""
    raise NotImplementedError("TODO: write split() - deterministic 80/20 split")


def accuracy(model, rows):
    """TODO: return the fraction of rows where model.predict(text) == label."""
    raise NotImplementedError("TODO: write accuracy() - correct / total")


def load_corpus():
    """(given) Combine the two lists, dropping TODO placeholder lines."""
    rows = [("pos", t) for t in POSITIVE] + [("neg", t) for t in NEGATIVE]
    return [(lab, t) for lab, t in rows if not t.startswith("TODO")]


if __name__ == "__main__":
    print("TASK 1: sentiment classifier on your own corpus\n")

    rows = load_corpus()
    n_pos = sum(1 for lab, _ in rows if lab == "pos")
    n_neg = sum(1 for lab, _ in rows if lab == "neg")
    print(f"corpus: {len(rows)} sentences ({n_pos} positive, {n_neg} negative)")
    if len(rows) < 120:
        print(f"\nNOT READY: Task 1 needs 120+ sentences, you have {len(rows)}.")
        print("Write your own sentences in my_corpus.py (60+ positive, 60+ negative),")
        print("then run python Task1.py again.")
        raise SystemExit(1)

    # Baseline: always guessing the biggest class.
    majority = max(n_pos, n_neg) / len(rows)
    print(f"baseline (always guess the biggest class): {majority:.1%}\n")

    train, test = split(rows)
    print(f"train {len(train)} sentences, test {len(test)} sentences\n")

    model = NaiveBayes(alpha=1.0).fit(train)
    print("[1] The result")
    print(f"\n  accuracy on training set : {accuracy(model, train):.1%}")
    print(f"  accuracy on TEST set     : {accuracy(model, test):.1%}")

    print("\n[2] Five test sentences it got wrong (write a reason for each in the report)")
    shown = 0
    for lab, t in test:
        if model.predict(t) != lab and shown < 5:
            shown += 1
            print(f"  true {lab}: {t}")
    if shown == 0:
        print("  (none - the model got every test sentence right)")
