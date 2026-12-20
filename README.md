# Amazon Book Reviews: RNN vs LSTM vs GRU

Predicting the star rating of a book review from its text, with three recurrent models that differ only in their recurrent layer.

The rating is never an input. The review text goes in, the model returns one of five classes, and the star the reviewer actually gave is the label.

## Results

19,773 reviews, split 15,818 for training and 3,955 for validation, stratified, about 3,950 per star class. Same embedding, same 64 units, same output layer, same 5 epochs. Only the recurrent cell changes.

| Model | Validation accuracy | Validation loss | Trainable parameters | Training time |
|---|---|---|---|---|
| GRU  | 47.4% | 1.413 | 345,285 | 3.2 min |
| LSTM | 44.3% | 1.305 | 353,349 | 2.8 min |
| RNN  | 26.3% | 1.607 | 328,581 | 1.6 min |

## What the comparison shows

**The gates matter.** A plain RNN holds 26.3%. LSTM, which carries a separate cell state alongside its hidden state, and GRU, which uses reset and update gates on its hidden state without a separate cell state, hold 44.3% and 47.4%. The review is cut to 200 tokens and the median review is 234 words, so most of the text sits far from the final time step. A vanilla RNN's gradient shrinks over 200 steps and it stops learning from the beginning of the review; the gated layers keep that information.

**The parameter counts are close.** 328k, 353k and 345k. The 18-point gap between the RNN and the GRU is not a bigger model winning, it is the same size of model with a memory that works.

**LSTM and GRU are close, and one seed does not settle them.** Three points apart here. In most text work they trade places depending on the data and the seed; treat that ordering as this run's, not as a rule.

## Early stopping: tried, and not used

The same setup was also run with `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` and a ceiling of 25 epochs, so each model would stop at its own best epoch instead of at 5.

| Model | Best epoch | Epochs run | Validation accuracy | Validation loss | Training time |
|---|---|---|---|---|---|
| GRU  | 3 | 6 | 43.5% | 1.243 | 2.0 min |
| LSTM | 3 | 6 | 35.3% | 1.433 | 2.0 min |
| RNN  | 2 | 5 | 25.8% | 1.582 | 0.8 min |

It was not used, because on this data validation loss and validation accuracy pull apart. The GRU's loss bottoms out at epoch 3, then climbs to 1.420 by epoch 6 while its accuracy keeps rising to 47.2% and its training accuracy goes from 47.9% to 69.6%. Stopping on loss keeps the model that is least overconfident, which is the right choice when probabilities matter, and the wrong one when the only thing being reported is accuracy. Within that run, the epoch-3 model that loss selected scored 43.5% while epoch 6 in the same run scored 47.2%, so for an accuracy-only report the later epoch was the better one.

One caveat: the early-stopping numbers come from a separate rebuild of this notebook, with a different Keras build and a different seed handling. Compare it with the table above loosely, and read the epoch-3 versus epoch-6 line inside that run as the reliable part.

## What this does not show

**Not a tuned comparison.** Vocabulary size, sequence length, embedding size, units, learning rate and epoch count are fixed at reasonable defaults. A better score is available with tuning; that would be a different experiment.

**Not a per-setting breakdown.** All three models share the same preprocessing, so the difference between them is the recurrent layer. The effect of each individual setting on its own was not measured.

**Not a final estimate.** The scores are validation scores, used for comparison. A separate test set would be needed for an unbiased final number.

**Not a strong classifier in absolute terms.** Five ordered classes whose neighbours read alike is a hard target. A 64-unit recurrent network trained from scratch on 15,818 reviews has a low ceiling; pretrained language models reach far higher on the same task.

## Dataset

The `Books` category of Amazon Reviews 2023 (McAuley Lab). Reviews of at least 120 words were kept, balanced at about 4,000 per star rating, HTML was cleaned, and sentences that state the rating out loud ("I give it five stars") were removed so the label cannot leak into the input.

The CSV is not committed because of its size. `download_data.py` rebuilds it from the public HuggingFace copy of the dataset, with no packages beyond the Python standard library:

```
python download_data.py
```

It streams the Books reviews file, applies the same filters, and writes `amazon-books-reviews.csv` next to itself, with two columns, `rating` (1-5) and `text`. The full file is about 20 GB, but the script stops as soon as every rating has 4,000 reviews, so it reads about 630,000 reviews (465 MB) and takes around half a minute on a fast connection. Place the CSV in the same folder as the notebook.

The rebuild is not byte-identical to the CSV behind the results above. It takes exactly 4,000 reviews per rating where the original run ended at about 3,950, so it holds 20,000 reviews instead of 19,773; 19,754 of those 19,773 original rows come back word for word, and the rest differ only in a few HTML artifacts. Retraining on it gives close numbers, not the same ones.

## Run it

```
pip install tensorflow scikit-learn pandas matplotlib
```

Open the notebook and run it top to bottom. About eight minutes on one CPU core.

## Files

- `Amazon_Reviews_RNN_LSTM_GRU_Lab.ipynb` - the notebook, executed, with the training log, the accuracy and loss curves, and the predictions for a new review
- `results.csv` - the comparison table
- `download_data.py` - rebuilds `amazon-books-reviews.csv` from the public dataset
