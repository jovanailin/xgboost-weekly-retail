# Data

## Source and terms

The analysis uses **Carbo-Loading: A Relational Database**, one of the
[Source Files](https://www.dunnhumby.com/source-files/) published by dunnhumby: a sample of loyalty-card
transactions of a grocery retailer in four categories (pasta, pasta sauce, syrups and pancake mixes) over
104 weeks.

The data are © dunnhumby, all rights reserved. **No part of them is in this repository.** It holds only code,
figures and aggregated results. To run the code, download the data from dunnhumby yourself.

## Where to put the files

Download `dunnhumby_Carbo-Loading.zip` from the page above and unzip it into `data/raw/`. The code looks for
`dh_transactions.csv` anywhere under `data/raw/`, so the folders of the zip can stay as they are. Both
`data/raw/` and `data/processed/` are git-ignored.

## The files the code reads

| File | Rows | Columns used |
| --- | ---: | --- |
| `dh_transactions.csv` | 5,197,681 | `upc`, `store`, `week`, `units`, `dollar_sales`, `basket`, `geography` |
| `dh_product_lookup.csv` | 927 | `upc`, `product_description`, `commodity`, `brand`, `product_size` |
| `dh_causal_lookup.csv` | 351,372 | `upc`, `store`, `week`, `feature_desc`, `display_desc` |

One row of the transactions is one product in one shopping basket. `week` runs from 1 to 104, and `geography`
is one of two regions. The causal file says in which weeks a product was in the retailer's weekly flyer
(`feature_desc`) or on a special display in a store (`display_desc`); its records start in week 43.

## `data/processed/weekly_table.parquet`

Written on first use by `retailxgb.table.load_table()`: 9,109,026 rows and 44 columns, 192 MB. One row is one
store-product pair in one target week, for target weeks 44 to 104 and for every pair that had its first sale
before that week. It is derived row by row from the dunnhumby data, so it is not in git either.

| Columns | Meaning |
| --- | --- |
| `store`, `upc`, `pid`, `week` | the pair, its running number, and the target week |
| `units`, `sold` | **targets**: units sold in the target week, and whether there was a sale |
| `units_lag1` … `units_lag4`, `units_lag52` | units 1, 2, 3, 4 and 52 weeks before the target week |
| `units_sum4`, `units_sum8`, `units_sum13`, `units_sum26` | units in the last 4, 8, 13 and 26 weeks |
| `weeks_sold4`, `weeks_sold8`, `weeks_sold13`, `weeks_sold26` | number of weeks with a sale in those windows |
| `units_when_sold26` | mean units in a week with a sale, last 26 weeks |
| `weeks_since_last_sale`, `pair_age`, `share_weeks_sold` | weeks since the last and since the first sale; share of weeks with a sale since the first one |
| `product_units_lag1`, `product_units_sum4`, `product_stores_lag1` | the product in all stores: units last week and in the last 4 weeks, stores that sold it last week |
| `price_lag1`, `price_vs_13w` | the product's median price per unit last week, and that price over its 13-week mean |
| `store_trips_lag1`, `store_trips_mean4`, `store_products_mean4` | the store: baskets last week and per week over 4 weeks, products sold per week |
| `similar_bought1`, `similar_bought4` | share of the 20 most similar stores that sold the product last week, and in the last 4 weeks |
| `region_width4` | share of the other stores in the region that sold the product in the last 4 weeks |
| `feature`, `display`, `feature_last_week`, `display_last_week` | flyer and display, in the target week and the week before |
| `region`, `commodity`, `brand`, `private_label`, `size_oz` | description of the store and the product |
| `weeks_sold52` | weeks with a sale in the last 52; not a feature, it defines regular pairs |

The 37 features are listed in `retailxgb.table.FEATURES`. All of them use only the weeks before the target
week, except `feature` and `display`: a retailer plans its flyer in advance, so the promotion of the target
week is treated as known.
