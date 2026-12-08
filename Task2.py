"""Task 2 (6 marks): unigrams, then + bigrams, then negation marking.

Compare three feature sets on YOUR corpus (my_corpus.py):
  A. unigrams only
  B. unigrams + bigrams
  C. unigrams + bigrams + negation marking (NOT_ prefix)

Negation marking: after a negation word (not / no / never / n't), prefix every
following word with NOT_ until the next punctuation mark. Example:
  "this is not a good movie" -> ... "NOT_a", "NOT_good", "NOT_movie"
so "good" after "not" no longer counts as the positive word "good".

Compare with accuracy, confusion matrix and F1, using 5-fold cross-validation.
Then say if each gain is bigger than the noise: the standard deviation across
the 5 folds IS the noise. A gain smaller than about one standard deviation is
probably not a real gain - with a few hundred test sentences, a 1% gap is only
a couple of sentences.

This file reuses the NaiveBayes class from Task1.py (import it, do not copy it).

Run:  python Task2.py
"""

import math
import random
from collections import Counter

from my_corpus import POSITIVE, NEGATIVE
from Task1 import NaiveBayes, clean, tokenize, load_corpus, SEED

NEGATIONS = {"not", "no", "never", "n't", "cannot", "can't", "won't", "don't",
             "didn't", "isn't", "wasn't", "couldn't", "shouldn't"}


def features_uni(text):
    """TODO: return the unigram features of the text (use tokenize())."""
    raise NotImplementedError("TODO: write features_uni() - tokenize(text)")


def features_bi(text):
    """TODO: return unigrams + bigrams ("word1 word2") of the text."""
    raise NotImplementedError("TODO: write features_bi() - unigrams + bigrams")


def features_neg(text):
    """TODO: return unigrams + bigrams + negation marking: after a negation
    word, prefix every following word with NOT_ until punctuation ends the
    scope. (Decide: do the NOT_ words also appear as bigrams? Say so in the
    report.)"""
    raise NotImplementedError("TODO: write features_neg() - bigrams + NOT_ marking")


def kfold_split(rows, k=5, seed=SEED):
    """TODO: shuffle a copy of rows with random.Random(seed) and return a list
    of k folds (lists of rows), as equal in size as possible."""
    raise NotImplementedError("TODO: write kfold_split() - k equal folds")


def confusion_matrix(model, rows, classes):
    """TODO: return {true class: Counter(predicted class)} over rows.
    Rows are the truth, columns are the prediction."""
    raise NotImplementedError("TODO: write confusion_matrix() - rows=true, cols=predicted")


def per_class_scores(table, classes):
    """TODO: return {class: (precision, recall, f1)} from the confusion table.
    precision = TP / (TP + FP); recall = TP / (TP + FN);
    F1 = 2 * P * R / (P + R). Return 0.0 where a denominator is 0."""
    raise NotImplementedError("TODO: write per_class_scores() - P, R, F1 per class")


def accuracy(model, rows):
    """TODO: return the fraction of rows where model.predict(text) == label."""
    raise NotImplementedError("TODO: write accuracy() - correct / total")


def run_cv(featurize, rows, k=5):
    """(given) 5-fold cross-validation for one feature set. Returns the list of
    per-fold accuracies and the confusion table over all folds."""
    folds = kfold_split(rows, k)
    classes = sorted(set(lab for lab, _ in rows))
    accs = []
    table = {a: Counter() for a in classes}
    for i in range(k):
        test = folds[i]
        train = [r for j, f in enumerate(folds) if j != i for r in f]
        model = NaiveBayes(alpha=1.0, featurize=featurize).fit(train)
        accs.append(accuracy(model, test))
        for lab, t in test:
            table[lab][model.predict(t)] += 1
    return accs, table, classes


def mean_std(values):
    """(given) Mean and (sample) standard deviation of a list of numbers."""
    m = sum(values) / len(values)
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return m, math.sqrt(var)


if __name__ == "__main__":
    print("TASK 2: unigrams, + bigrams, + negation marking (5-fold CV)\n")

    rows = load_corpus()
    print(f"corpus: {len(rows)} sentences")
    if len(rows) < 120:
        print(f"\nNOT READY: Task 2 needs the 120+ sentence corpus from Task 1,")
        print(f"you have {len(rows)}. Fill in my_corpus.py first, then run again.")
        raise SystemExit(1)

    results = {}
    for name, featurize in (("A. unigrams", features_uni),
                            ("B. + bigrams", features_bi),
                            ("C. + negation (NOT_)", features_neg)):
        accs, table, classes = run_cv(featurize, rows)
        mean, std = mean_std(accs)
        results[name] = (mean, std)
        print(f"[{name}]")
        print(f"  per-fold accuracy: {', '.join(f'{a:.1%}' for a in accs)}")
        print(f"  mean accuracy: {mean:.1%}  (+/- {std:.1%} is the noise)\n")
        print("  confusion matrix (rows = truth, columns = prediction)")
        print("  " + " " * 12 + "".join(f"{c:>10}" for c in classes))
        for a in classes:
            print(f"  {a:<12}" + "".join(f"{table[a][b]:>10}" for b in classes))
        scores = per_class_scores(table, classes)
        print(f"\n  {'class':<12}{'precision':>10}{'recall':>9}{'F1':>8}")
        for c in classes:
            p, r, f = scores[c]
            print(f"  {c:<12}{p:>10.2f}{r:>9.2f}{f:>8.2f}")
        macro = sum(f for _, _, f in scores.values()) / len(classes)
        print(f"\n  macro-F1: {macro:.2f}\n")

    print("[comparison] is each gain bigger than the noise?")
    names = list(results)
    for i in range(1, len(names)):
        gain = results[names[i]][0] - results[names[i - 1]][0]
        noise = results[names[i]][1]
        verdict = "bigger than the noise" if abs(gain) > noise else "NOT bigger than the noise"
        print(f"  {names[i]} vs {names[i - 1]}: gain {gain:+.1%}, noise +/- {noise:.1%} -> {verdict}")
    print("\nWrite your own conclusion in the report: which feature set wins, and")
    print("whether the gains are real or just a few sentences of luck.")
