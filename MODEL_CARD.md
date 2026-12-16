# Model card: IMDB sentiment models

Three binary sentiment classifiers for English film reviews, trained on the Large Movie
Review Dataset (Maas et al., 2011). Each returns the probability that a review is positive.

| | TF-IDF + logistic regression | BiLSTM | DistilBERT |
|---|---|---|---|
| Files | `models/tfidf-logreg/` (4 MB) | `models/bilstm/` (17 MB, float16) | `models/distilbert/` (255 MB, local only) |
| Parameters | 200,000 (one per word or word pair) | 8.3 million | 66 million |
| Input limit | none | first 400 tokens | 512 tokens (first 128 + last 382) |
| Test accuracy here | 91.3% | 89.3% | train on a GPU |

Scores are on a random 50/50 split of the de-duplicated reviews; see the README for why and
for the expected scores on the official split.

## Intended use

- Teaching and comparing NLP methods, and showing how explanations differ between them.
- Rough sentiment of English, film-review-like text, where an occasional mistake is harmless.

## Not intended for

- Decisions about people, such as moderation, hiring or grading.
- Other domains (product reviews, tweets, news) without checking accuracy there first.
- Languages other than English. Code-mixed text such as Hinglish will mostly fall back to
  the English words it contains.

## Known limitations

- **Sarcasm and irony.** "What a masterpiece, I only checked my phone twelve times" reads as
  positive to both bundled models. The confident mistakes in `results/report.md` show more.
- **Negation of negative words.** "Not a bad film at all, I was never bored" comes out as
  strongly negative from both bundled models, because "bad" and "bored" outweigh "not" and
  "never". Pre-trained transformers such as DistilBERT usually cope better; train it and
  compare the explanations in the app.
- **Mixed reviews.** IMDB keeps only clearly positive (7 to 10 stars) and clearly negative
  (1 to 4 stars) reviews, so a lukewarm 5-star review has no right answer here and the
  probability will often sit near 50%.
- **Length.** The BiLSTM never sees words past its 400th token, which costs it about
  3 points on reviews longer than 512 words.
- **Calibration.** The BiLSTM is over-confident (calibration error 0.057 against 0.027 for
  the baseline), so treat its 99% as "probably", not "certainly".
- **Label noise.** A few test reviews are arguably mislabelled; at 90%+ accuracy these make
  up a visible share of the remaining errors.

## Bias

The reviews come from IMDB users in the 2000s, who skew towards English-speaking, online film
fans. Words for groups of people can pick up sentiment from how films about them were
reviewed. The explanations in the app make this visible: if a name, nationality or identity
term carries a strong score for a review, the model has learned a shortcut, not a fact.

## Explanations

The app shows *leave one word out* (occlusion) for every model and *integrated gradients*
for the neural ones. Both describe what changes the model's output, not why a person would
call the review positive, and they can disagree. Long reviews are capped for occlusion in the
app to keep it fast.
