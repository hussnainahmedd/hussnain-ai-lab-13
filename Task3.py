"""Task 3 (7 marks): scaled dot-product attention, written by hand.

Write your own matrix multiply and your own attention - no numpy, no
library. The demo file in the lecture is reference only - do not copy it.

  Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V

  Q  query : what am I looking for?   (one row per token)
  K  key   : what do I contain?       (one row per token)
  V  value : what do I hand over if chosen?

What this file must do (fill in every TODO):
  1. matmul(A, B)            - your own matrix multiply (lists of lists).
  2. transpose(A)            - your own transpose.
  3. softmax(row)            - softmax that adds to 1 (subtract the max first).
  4. attention(Q, K, V, causal=False) - scores = Q K^T / sqrt(d); if causal,
     hide future tokens (set them to a very negative number BEFORE softmax);
     weights = softmax of each row; output = weights x V. Return (output, weights).
  5. positional_encoding(n, dim) - the sinusoidal encoding from
     "Attention Is All You Need": sin on even rows, cos on odd rows.
  6. Order-blindness with YOUR OWN sentence: pick two sentences that differ
     only in word order (e.g. who did what to whom), run attention on both
     with and without positions, and show the output for the key word is
     identical without positions and different with them.
  7. Explain BERT vs GPT using YOUR numbers: the weights you printed (the
     causal mask puts zeros above the diagonal; BERT has no mask).

Run:  python Task3.py
"""

import math

# --- YOUR numbers: pick your own small example below. ---------------------
# 3 tokens, 2 numbers each. Any small numbers work - these are yours to choose.
TOKENS = ["the", "cat", "sat"]
X = [[1.0, 0.0],
     [0.0, 1.0],
     [1.0, 1.0]]

# --- YOUR sentence pair for the order-blindness test. ----------------------
# Two sentences with the same words in a different order. The key word is the
# one whose output you compare (it must appear in both sentences).
SENTENCE_1 = ["the", "dog", "bit", "the", "man"]
SENTENCE_2 = ["the", "man", "bit", "the", "dog"]
KEY_WORD = "bit"


def matmul(A, B):
    """TODO: return A x B for lists of lists. Result[i][j] is the dot product
    of row i of A and column j of B. No numpy."""
    raise NotImplementedError("TODO: write matmul() - your own matrix multiply")


def transpose(A):
    """TODO: return the transpose of A (rows become columns)."""
    raise NotImplementedError("TODO: write transpose()")


def softmax(row):
    """TODO: return softmax(row): exp(x - max) / sum, so the row adds to 1."""
    raise NotImplementedError("TODO: write softmax() - subtract the max first")


def attention(Q, K, V, causal=False):
    """TODO: scaled dot-product attention. Steps:
    1. scores = matmul(Q, transpose(K)), each divided by sqrt(d), d = len(K[0]).
    2. if causal: a token may not look ahead, so set scores[i][j] to -1e9
       wherever j > i (BEFORE softmax, so the weight becomes 0).
    3. weights = [softmax(row) for row in scores] (every row adds to 1).
    4. output = matmul(weights, V).
    Return (output, weights)."""
    raise NotImplementedError("TODO: write attention() - softmax(Q K^T / sqrt(d)) V")


def positional_encoding(n_positions, dim):
    """TODO: sinusoidal encoding. For position pos and dimension i:
    angle = pos / (10000 ** ((i - i % 2) / dim)); sin(angle) if i is even,
    cos(angle) if i is odd. Return a list of n_positions rows of length dim."""
    raise NotImplementedError("TODO: write positional_encoding() - sin/cos by position")


def show(name, M, rows=None, cols=None, width=7):
    """(given) Print a small matrix with row/column labels, 2 decimals."""
    print(f"  {name}")
    if cols:
        print("  " + " " * 8 + "".join(f"{c:>{width}}" for c in cols))
    for i, row in enumerate(M):
        label = f"{rows[i]:<8}" if rows else "        "
        print("  " + label + "".join(f"{x:>{width}.2f}" for x in row))


if __name__ == "__main__":
    print("TASK 3: scaled dot-product attention, written by hand\n")

    print("[1] Attention by hand: three tokens, two numbers each\n")
    print("  tokens:", TOKENS)
    show("X  (Q, K and V are all X here)", X, TOKENS, ["x1", "x2"])
    raw = matmul(X, transpose(X))
    print()
    show("scores = Q K^T", raw, TOKENS, TOKENS)
    scaled = [[x / math.sqrt(2) for x in r] for r in raw]
    print()
    show("scaled = scores / sqrt(2)", scaled, TOKENS, TOKENS)
    out, weights = attention(X, X, X)
    print()
    show("weights = softmax of each row (every row adds to 1)", weights, TOKENS, TOKENS)
    print()
    show("output = weights x V", out, TOKENS, ["o1", "o2"])
    print("\n  Each output is a WEIGHTED AVERAGE of the value rows.")
    print("  Write, in the report, what the weights say about your own numbers.")

    print("\n[2] BERT versus GPT: the only difference is a mask")
    print("  (TODO: build a small random embedding matrix E for 4 tokens, run")
    print("  attention(E, E, E) with causal=False and causal=True, and show both")
    print("  weight tables here. The causal one must have zeros above the diagonal.)")

    print("\n[3] Attention on its own cannot tell word ORDER")
    print(f"  sentence 1: {' '.join(SENTENCE_1)}")
    print(f"  sentence 2: {' '.join(SENTENCE_2)}")
    print("  (TODO: give each word a small fixed vector, build Q/K/V with three")
    print("  small random projection matrices, and run attention on both sentences")
    print("  with add_positions=False and add_positions=True. Compare the output")
    print("  for the key word. Without positions the difference must be 0.000000;")
    print("  with positions it must be clearly different.)")
    print(f"\n  key word: {KEY_WORD!r} (it must appear in both sentences)")

    print("\n[4] BERT vs GPT, in your own words (write this in the report)")
    print("  Use YOUR printed weights: BERT reads both directions (no mask), GPT")
    print("  reads left to right only (causal mask). Say which task each one fits")
    print("  and why, using the numbers above as the evidence.")
