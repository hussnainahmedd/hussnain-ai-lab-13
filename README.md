# AI Lab 13 — Natural Language Processing

CS344L Artificial Intelligence Lab, Week 13 (Air University). Teacher: Raja Faisal Umar.

Plain Python only. No packages need to be installed. No API key, no internet.

## The assignment (20 marks)

Your own corpus, your own code. The demo files in the lecture are reference
only — do not copy them.

- **Task 1 (7 marks)** — `Task1.py`: a sentiment classifier on your OWN corpus
  of 120+ sentences. Write the cleaner, tokenizer and Naive Bayes. Report the
  baseline, train and test accuracy, and five errors with a reason each.
- **Task 2 (6 marks)** — `Task2.py`: unigrams, then + bigrams, then negation
  marking (`NOT_` prefix). Compare with accuracy, confusion matrix and F1,
  using 5-fold cross-validation. Say if each gain is bigger than the noise.
- **Task 3 (7 marks)** — `Task3.py`: scaled dot-product attention with your own
  matrix multiply and a causal mask. Show the order-blindness with your own
  sentence, and explain BERT vs GPT using YOUR numbers.

## Files

- `my_corpus.py` — YOUR corpus. 120+ sentences in your own words
  (60+ positive, 60+ negative). TODO placeholders are in there now.
- `Task1.py` — sentiment classifier scaffold (cleaner, tokenizer, Naive Bayes).
- `Task2.py` — features comparison scaffold (unigrams / bigrams / negation).
- `Task3.py` — attention scaffold (own matmul, softmax, causal mask).
- `screenshots/` — Run-window outputs (PyCharm style) appear here once the
  tasks are filled in and run.

## What to do

1. Write your 120+ sentences in `my_corpus.py` (your own words, both lists).
2. Fill in every `TODO` in `Task1.py`, then `Task2.py`, then `Task3.py`.
   The `TODO` comments say exactly what each function must do.
3. Run each file and check the output:
   ```bash
   python Task1.py
   python Task2.py
   python Task3.py
   ```
   (On Windows / PyCharm: `python` instead of `python3`.)
4. Send the filled-in folder back. The report is built from the real outputs
   of YOUR code on YOUR corpus, with PyCharm Run-window screenshots.

## The lecture demo (for reference only)

The Week 13 lecture deck walks through the same ideas on two public datasets
(2,000 movie-review sentences, 600 Brown Corpus passages) in eight parts:
preprocessing, tokenization, TF-IDF features, Naive Bayes sentiment,
four-class classification, attention, Transformers/BERT/GPT, and the honest
limits of pre-trained models. Those demo files are reference — the assignment
above is what gets marked.
