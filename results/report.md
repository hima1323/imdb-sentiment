# Results

Test set: 24,791 reviews (source: `csv`).

| Model | Accuracy (95% CI) | F1 | ROC AUC | ECE | Train time |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 91.29% (90.96% to 91.63%) | 0.9136 | 0.9708 | 0.0273 | 1.0 min (cpu) |
| BiLSTM | 89.29% (88.92% to 89.70%) | 0.8939 | 0.9593 | 0.0565 | 34.8 min (cpu) |

## Paired significance (McNemar, exact)

| A vs B | only A right | only B right | p-value |
|---|---|---|---|
| TF-IDF + LogReg vs BiLSTM | 1,168 | 673 | 5e-31 |

## Agreement

| model A | model B | both right | only A right | only B right | both wrong |
|---|---|---|---|---|---|
| tfidf-logreg | bilstm | 86.58% | 4.71% | 2.71% | 5.99% |
| all models |  |  |  |  | 5.99% |

## Accuracy on hard slices

| slice | reviews | TF-IDF + LogReg | BiLSTM |
|---|---|---|---|
| all reviews | 24,791 | 91.29% | 89.29% |
| length < 128 words | 6,572 | 91.07% | 89.65% |
| length 128-255 words | 11,116 | 91.49% | 89.64% |
| length 256-511 words | 5,304 | 90.89% | 89.20% |
| length 512-1023 words | 1,780 | 92.02% | 86.18% |
| length 1024+ words | 19 | 94.74% | 84.21% |
| 3+ negation words | 13,154 | 91.25% | 88.83% |
| contrast word (but, however...) | 19,808 | 90.88% | 88.83% |
| exclamation mark | 8,541 | 91.65% | 89.60% |

## Most confident mistakes of TF-IDF + LogReg

Read these before trusting the numbers: several are sarcastic, mixed, or arguably mislabelled.

- **true negative, 100.0% sure of the opposite**: this is a great movie. I love the series on tv and so I loved the movie. One of the best things in the movie is that Helga finally admits her deepest darkest secret to Arnold!!! that was great. i loved it it was pretty funny too. It's a great movie! Doy!!!
- **true positive, 100.0% sure of the opposite**: This movie has everything that makes a bad movie worth watching - sloppy editing, little to no continuity, insane dialog, bad (you might even say non-existent) acting, pointless story lines, shots that go on FAR too long...and it's perfect for MST3K-style riffing, not to mention ...
- **true positive, 100.0% sure of the opposite**: This flick is sterling example of the state of erotic B-movies: bad porn movies without the hardcore sex. The plot in this one isn't so bad as these things go; it involves a female lawyer trying to prove her lover is innocent of killing his wife. The rest of the movie, however, l...
- **true negative, 100.0% sure of the opposite**: normally i'm not the sort to be scared by horror movies, but this movie is the exception. some how this movie got into my mind!!! it is a very simple movie but at the same time extremelly effective, it has great atmosphere and this leads to some shocking moments, the girls father...
- **true positive, 100.0% sure of the opposite**: If the creators of this film had made any attempt at introducing reality to the plot, it would have been just one more waste of time, money, and creative effort. Fortunately, by throwing all pretense of reality to the winds, they have created a comedic marvel. Who could pass up a...

## Figures

![confusion_matrices.png](figures/confusion_matrices.png)
![reliability.png](figures/reliability.png)
![accuracy_by_length.png](figures/accuracy_by_length.png)
