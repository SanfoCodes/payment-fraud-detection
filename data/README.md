# Data

## Source

**Credit Card Fraud Detection**, published by the Machine Learning Group of the Université Libre de Bruxelles (ULB) with the payment company Worldline.

- Original: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Reference: Dal Pozzolo, A., Caelen, O., Johnson, R. A. and Bontempi, G. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium on Computational Intelligence and Data Mining, 2015.

It contains real card transactions made by European cardholders over two days in September 2013.

The file is **not stored in this repository** (about 100 MB). `python run_pipeline.py` downloads it into `data/raw/` on first run from a public GitHub copy of the Kaggle file (the address is in `src/config.py`). If that copy is ever unavailable, download `creditcard.csv` from the Kaggle page above and place it in `data/raw/`.

The copy matches the original on the published facts: 284,807 rows, 31 columns, 492 frauds, no missing values. Its decimals are rounded to nine places.

## Columns

| Column | Meaning |
|---|---|
| `Time` | Seconds between this transaction and the first one in the file. The file covers 48 hours. |
| `V1` to `V28` | Details of the transaction and the card, transformed by the publisher with principal component analysis (PCA) so that no customer information can be read from them. What each one originally meant is not published. |
| `Amount` | Transaction amount in euros. |
| `Class` | 1 = fraud, 0 = genuine. Renamed to `fraud` when loaded. |

## Cleaning

| Decision | Why |
|---|---|
| Remove 1,081 exact duplicate rows (19 of them frauds) | A row identical in every column, including the time, adds no information, and a copy could land on both sides of the train and test split. This leaves 283,726 transactions and 473 frauds. |
| Sort by `Time` | The split is by time. |

## What the data cannot tell you

- **No customer or card ID.** It is not possible to build the features real fraud systems depend on most, such as "this card's fifth transaction in ten minutes" or "first time at this merchant".
- **Anonymous features.** The model can say V17 matters, but not what V17 is.
- **Two days.** There is no way to see how fraud patterns change over weeks or months.
- **Labels are final.** In practice fraud is confirmed days or weeks later, when the customer disputes the charge.
