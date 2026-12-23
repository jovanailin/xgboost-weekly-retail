# Which products will sell next week, and how many: weekly retail forecasting with XGBoost

By Jovana Ilin.

A grocery chain has more than a hundred thousand store-product pairs, and in a given week four out of five of
them sell nothing. This repository forecasts such data one week ahead with two XGBoost models on one table of
features:

1. a **classifier** for whether a pair sells next week; its probabilities give every store a short list of
   products;
2. a **regression** for how many units a pair sells in a week in which it sells.

Every step is compared with a simple rule. The data are dunnhumby's public Carbo-Loading sample: 5.2 million
purchases of pasta, pasta sauce, syrups and pancake mixes in 387 stores over 104 weeks, 927 products.

- Blog post: [Which products will sell next week, and how many: weekly retail forecasting with XGBoost](https://jovanailin.com/posts/industry/02-xgboost-weekly-retail/)
- Every number below: [`reports/results.json`](reports/results.json)
- The data, where to get them and what the table holds: [`data/README.md`](data/README.md)

## Main findings

Everything is measured on the last 8 weeks (97 to 104), which no model saw during training. A week has
413 candidate products per store, and 86 of them sell.

**The list.** With α = 1.5 a store's list has 125 products, 30% of its candidates. The rule it is compared
with has lists of the same length: the products that sold in the most of the last 13 weeks. A pair is
*regular* if it sold in at least 13 of the previous 52 weeks.

| | Sales on the list: classifier | Sales on the list: rule | List that sold: classifier | List that sold: rule |
| --- | ---: | ---: | ---: | ---: |
| Regular pairs (77% of the units) | 89% | 84% | 48% | 48% |
| Irregular pairs (23% of the units) | 18% | 21% | 35% | 27% |
| All pairs | 68% | 65% | 47% | 45% |

**The quantity**, on the 179,987 pairs that were on the list and sold (2.0 units on average):

| | RMSE | Weighted RMSE | Predicted units, of the units sold |
| --- | ---: | ---: | ---: |
| Always 1 unit | 1.95 | 2.60 | 50% |
| Pair's median, last 52 weeks | 1.51 | 1.81 | 80% |
| Pair's mean, last 26 weeks | 1.47 | 1.82 | 106% |
| Pair's mean, pulled towards the product's mean | 1.44 | 1.77 | 105% |
| **XGBoost regression** | **1.37** | **1.66** | **98%** |

- **The probabilities mean what they say.** The classifier is trained without class weights. Its
  probabilities add up to 97% of the number of pairs that sold, and to between 94% and 101% in every single
  week. That sum sets the length of each store's list.
- **The models beat the rules, but not by much.** The list catches 68% of the pairs that sold against 65% for
  the rule. The regression is 4% better than the best simple rule, and 6% better when pairs are weighted by
  their revenue.
- **Regular and irregular pairs are two different problems.** The list covers nine of ten regular sales and
  fewer than one of five irregular ones.
- **Most of the quantity error is chance.** A weekly quantity is, in effect, the number of shoppers who
  happened to buy. A model that knew every pair's true mean would still have an RMSE of about 1.26 (an
  estimate). The regression covers three quarters of the way from one number for every pair (1.68) to that
  floor.
- **A hit rate can reward a lazy forecast.** Counting a forecast as a hit when it misses by at most a third of
  the units sold, "always 1 unit" hits 53% of the sales and the regression 48%, because half of these sales
  are exactly one unit. Counted by units it is 26% against 48%.
- **Both models together.** Probability times quantity, over all candidates, has an RMSE of 0.77 against
  0.80 for the mean of the last 13 weeks, and adds up to 5% below the units sold. The quantities of the pairs
  on the lists add up to 45% too many, because more than half of a list does not sell.
- **New information comes from outside the pair.** Of five groups of extra features tried on the validation
  weeks, only "what the 20 most similar stores sold" helped.

## Run it

```bash
git clone https://github.com/jovanailin/xgboost-weekly-retail.git
cd xgboost-weekly-retail
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest                                      # 13 tests on synthetic data, a few seconds

# download the data from dunnhumby and unzip them into data/raw/ (see data/README.md), then:
python -m retailxgb.train --save blog-v1    # the table, both models and their scores, a few minutes
python -m retailxgb.figures                 # reports/figures/ and reports/results.json, about 1 minute
```

The first run builds the weekly table (half a minute) and caches it in `data/processed/`. The results in
`reports/` were produced with XGBoost 3.5.0.

**Trained models are not in git.** `--save` writes them to the git-ignored folder `models/<tag>/`. To keep
them in a private Hugging Face repository instead, run `pip install -e ".[hub]"`, log in to Hugging Face, and
put the repository id in the environment variable `RETAILXGB_HF_REPO` or in a one-line, git-ignored file
`.hf_repo`. The files then only pass through a temporary folder (see `src/retailxgb/storage.py`).

## Layout

```
data/                    README.md only; raw/ and processed/ are not in git
src/retailxgb/           the package
  table.py               raw files -> weekly store x product table with 37 features; the split by time
  evaluate.py            the list per store and week; scores of lists and quantities
  train.py               both models, their settings and their scores on the test weeks
  storage.py             trained models in models/ or in a private Hugging Face repository
  figures.py             every figure and number of the blog post
tests/                   pytest suite on a small synthetic chain
reports/                 results.json and figures/
```

## Method

1. **Table.** One row is one store-product pair in one target week, for every week after the pair's first
   sale in that store: 160,540 pairs, 9.1 million rows, target weeks 44 to 104. The 37 features describe the
   history of the pair, the product in all stores, the store, other stores, promotions, and the product
   itself. All of them use only the weeks before the target week, except the flyer and display of the target
   week, which a retailer plans in advance. Weeks 44 to 88 are for training, 89 to 96 for validation and 97
   to 104 for the test.
2. **Leakage test.** Every sale from some week on is replaced with random numbers and the table is built
   again. No feature of that week may change. `tests/test_table.py` runs this on synthetic data; on the real
   data none of the 37 features changed.
3. **Classifier.** XGBoost with the logistic loss and no class weights, so that the probabilities stay
   calibrated. Early stopping on the validation weeks chose 69 trees; the final model is trained on the
   training and validation weeks.
4. **List.** For every store and week, the expected number of products sold is the sum of the store's
   probabilities. The list has α times that many products, the ones with the highest probabilities. α = 1.5
   was chosen on the validation weeks.
5. **Regression.** XGBoost with the Poisson loss (95 trees), trained only on rows with a sale. Its prediction
   is the mean number of units in a week with a sale.
6. **Scores.** Lists: the share of the pairs that sold that were on the list, and the share of the list that
   sold, for regular and irregular pairs. Quantities, on the pairs that were on the list and sold: RMSE, RMSE
   weighted by the pair's revenue in the previous 26 weeks, the predicted total over the units sold, and
   hits. Both models together: probability times quantity on every candidate.
7. **Noise floor.** Suppose every pair's mean were known and shoppers still arrived at random: a Poisson
   number of baskets, each with the observed distribution of units per basket. The variance of a week's
   units then follows from the mean, and the root of its average over the scored pairs is an estimate of the
   RMSE that no model of the mean can beat.

## What the analysis does not show

- **Demand that was not served.** A week without a sale may be a week without stock. The data cannot tell,
  so the models learn what was sold.
- **New products.** A product becomes a candidate in a store after its first sale there. First sales are
  under 1% of the units here.
- **Promotions known in advance.** The models see the flyer and display of the target week, which is fair
  only if they are planned before the forecast is made.
- **One retailer, four categories** of staple foods with steady demand, one week ahead. Over four weeks about
  half of all candidates sell, so a list leaves out much less.
- **Orders.** These are purchases by shoppers, not orders by stores. An order also needs the stock on hand,
  the delivery time and the pack size, and none of those are in the data.

## The data

dunnhumby, "Carbo-Loading: A Relational Database", from
[dunnhumby Source Files](https://www.dunnhumby.com/source-files/). © dunnhumby, all rights reserved. This
repository contains no part of the data, only code, figures and aggregated results. See
[`data/README.md`](data/README.md).
