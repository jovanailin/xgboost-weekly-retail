"""The weekly store x product table and its features.

One row is one store-product pair in one target week. `build_table` turns the raw
transactions into that table; every feature uses only the weeks before the target week,
except the promotions planned for it. The raw data are read from data/raw/ and the table
is cached in data/processed/; neither is in git (see data/README.md).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "processed"

N_WEEKS = 104
FIRST_TARGET_WEEK = 44            # promotion data start in week 43; week 43 is the first "last week"
VALID_WEEKS = range(89, 97)       # weeks 89-96
TEST_WEEKS = range(97, 105)       # weeks 97-104

CATEGORICAL = ["commodity", "brand", "feature", "display", "feature_last_week", "display_last_week"]

FEATURES = [
    "units_lag1", "units_lag2", "units_lag3", "units_lag4", "units_lag52",
    "units_sum4", "units_sum8", "units_sum13", "units_sum26",
    "weeks_sold4", "weeks_sold8", "weeks_sold13", "weeks_sold26",
    "units_when_sold26", "weeks_since_last_sale", "pair_age", "share_weeks_sold",
    "product_units_lag1", "product_units_sum4", "product_stores_lag1", "price_lag1", "price_vs_13w",
    "store_trips_lag1", "store_trips_mean4", "store_products_mean4",
    "similar_bought1", "similar_bought4", "region_width4",
    "region", "commodity", "brand", "private_label", "size_oz",
    "feature", "display", "feature_last_week", "display_last_week",
]


# ---------------------------------------------------------------- raw data
def load_raw():
    """Transactions, products and promotions, from wherever the download was unzipped under data/raw/."""
    found = sorted(RAW.rglob("dh_transactions.csv"))
    if not found:
        raise FileNotFoundError(f"dh_transactions.csv was not found under {RAW}; see data/README.md")
    folder = found[0].parent
    tx = pd.read_csv(folder / "dh_transactions.csv",
                     usecols=["upc", "dollar_sales", "units", "week", "store", "basket", "geography"])
    products = pd.read_csv(folder / "dh_product_lookup.csv")
    causal = pd.read_csv(folder / "dh_causal_lookup.csv")
    return tx, products, causal


def product_table(products):
    p = products.copy()
    p["private_label"] = (p["brand"] == "Private Label").astype(np.int8)
    size = p["product_size"].str.extract(r"(\d+(?:\.\d+)?)\s*OZ", flags=re.IGNORECASE)[0]
    p["size_oz"] = pd.to_numeric(size, errors="coerce")
    return p[["upc", "product_description", "commodity", "brand", "private_label", "size_oz"]]


# ---------------------------------------------------------------- features
def _last_sale_week(units):
    """For every pair and week w: the last week <= w with a sale (0 if none yet)."""
    weeks = np.arange(units.shape[1], dtype=np.int16)
    return np.maximum.accumulate(np.where(units > 0, weeks, 0).astype(np.int16), axis=1)


def _window(cum, t, k):
    """Sum over the k weeks before week t (weeks t-k .. t-1) from a cumulative sum."""
    return cum[:, t - 1] - cum[:, max(t - 1 - k, 0)]


def _similar_stores(cum_sold, t, pair_s, pair_u, n_stores, n_products, region, k=20):
    """What other stores bought before week t, as store x product matrices.

    Two stores are similar when they sold the same products in the 52 weeks before t
    (cosine similarity on the square root of the number of weeks with a sale).
    Returns the share of the k most similar stores that sold the product last week and
    in the last 4 weeks, and the share of the other stores in the region (last 4 weeks)."""
    def grid(values):
        m = np.zeros((n_stores, n_products), np.float32)
        m[pair_s, pair_u] = values
        return m

    profile = np.sqrt(grid(_window(cum_sold, t, 52)))
    norm = np.linalg.norm(profile, axis=1)
    active = norm > 0
    profile /= np.maximum(norm, 1e-9)[:, None]
    similarity = profile @ profile.T
    np.fill_diagonal(similarity, -1)
    similarity[:, ~active] = -1
    nearest = np.argpartition(-similarity, k, axis=1)[:, :k]

    sold1 = grid(_window(cum_sold, t, 1) > 0)
    sold4 = grid(_window(cum_sold, t, 4) > 0)
    share1, share4 = sold1[nearest].mean(axis=1), sold4[nearest].mean(axis=1)
    share1[~active] = share4[~active] = np.nan

    width4 = np.zeros_like(sold4)
    for r in np.unique(region):
        m = region == r
        width4[m] = (sold4[m].sum(axis=0) - sold4[m]) / max(m.sum() - 1, 1)
    return share1, share4, width4


def build_table(tx, products, causal):
    """One row per (store, product, target week t), for every pair that had
    its first sale before week t. Features use only weeks <= t-1, except the
    promotions planned for week t (mailer and display), which are known in advance."""
    weekly = (tx.groupby(["store", "upc", "week"], as_index=False)
                .agg(units=("units", "sum"), dollars=("dollar_sales", "sum")))
    pairs = weekly[["store", "upc"]].drop_duplicates().reset_index(drop=True)
    pairs["pid"] = np.arange(len(pairs))
    weekly = weekly.merge(pairs, on=["store", "upc"])

    n = len(pairs)
    units = np.zeros((n, N_WEEKS + 1), np.float32)            # column = week, column 0 unused
    units[weekly["pid"], weekly["week"]] = weekly["units"]
    sold = (units > 0).astype(np.float32)
    cum_units, cum_sold = units.cumsum(axis=1), sold.cumsum(axis=1)
    last_sale = _last_sale_week(units)
    first_sale = weekly.groupby("pid")["week"].min().reindex(range(n)).to_numpy()

    # product level: units, stores selling, median price per unit (forward filled)
    upcs = np.sort(pairs["upc"].unique())
    u_index = pd.Series(np.arange(len(upcs)), index=upcs)
    weekly["u"] = u_index[weekly["upc"]].to_numpy()
    prod_units = np.zeros((len(upcs), N_WEEKS + 1), np.float32)
    np.add.at(prod_units, (weekly["u"], weekly["week"]), weekly["units"])
    cum_prod_units = prod_units.cumsum(axis=1)
    prod_stores = np.zeros_like(prod_units)
    np.add.at(prod_stores, (weekly["u"], weekly["week"]), 1)
    pos = weekly[weekly["dollars"] > 0]
    med = (pos.assign(price=pos["dollars"] / pos["units"])
              .groupby(["u", "week"])["price"].median())
    prod_price = np.full_like(prod_units, np.nan)
    prod_price[med.index.get_level_values(0), med.index.get_level_values(1)] = med.to_numpy()
    prod_price = pd.DataFrame(prod_price).ffill(axis=1).to_numpy(np.float32)
    cum_prod_price = np.nan_to_num(prod_price).cumsum(axis=1)
    cum_prod_price_n = (~np.isnan(prod_price)).cumsum(axis=1)

    # store level: shopping trips (baskets) and number of products sold
    stores = np.sort(pairs["store"].unique())
    s_index = pd.Series(np.arange(len(stores)), index=stores)
    trips = tx.groupby(["store", "week"])["basket"].nunique()
    store_trips = np.zeros((len(stores), N_WEEKS + 1), np.float32)
    store_trips[s_index[trips.index.get_level_values(0)].to_numpy(), trips.index.get_level_values(1)] = trips.to_numpy()
    store_products = np.zeros_like(store_trips)
    np.add.at(store_products, (s_index[weekly["store"]].to_numpy(), weekly["week"]), 1)
    cum_trips, cum_store_products = store_trips.cumsum(axis=1), store_products.cumsum(axis=1)

    pair_u = u_index[pairs["upc"]].to_numpy()
    pair_s = s_index[pairs["store"]].to_numpy()
    store_region = tx.groupby("store")["geography"].first().reindex(stores).to_numpy()

    blocks = []
    for t in range(FIRST_TARGET_WEEK, N_WEEKS + 1):
        idx = np.nonzero(first_sale < t)[0]
        u, s = pair_u[idx], pair_s[idx]
        f = {"pid": idx.astype(np.int32), "week": np.full(len(idx), t, np.int16)}
        for k in (1, 2, 3, 4):
            f[f"units_lag{k}"] = units[idx, t - k]
        f["units_lag52"] = units[idx, t - 52] if t > 52 else np.full(len(idx), np.nan, np.float32)
        for k in (4, 8, 13, 26):
            f[f"units_sum{k}"] = _window(cum_units, t, k)[idx]
            f[f"weeks_sold{k}"] = _window(cum_sold, t, k)[idx]
        f["weeks_sold52"] = _window(cum_sold, t, 52)[idx]           # not a feature: defines regular pairs
        with np.errstate(invalid="ignore", divide="ignore"):
            f["units_when_sold26"] = np.where(f["weeks_sold26"] > 0, f["units_sum26"] / f["weeks_sold26"], np.nan)
        f["weeks_since_last_sale"] = (t - last_sale[idx, t - 1]).astype(np.float32)
        f["pair_age"] = (t - first_sale[idx]).astype(np.float32)
        f["share_weeks_sold"] = cum_sold[idx, t - 1] / f["pair_age"]

        f["product_units_lag1"] = prod_units[u, t - 1]
        f["product_units_sum4"] = _window(cum_prod_units, t, 4)[u]
        f["product_stores_lag1"] = prod_stores[u, t - 1]
        f["price_lag1"] = prod_price[u, t - 1]
        mean13 = _window(cum_prod_price, t, 13)[u] / np.maximum(_window(cum_prod_price_n, t, 13)[u], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            f["price_vs_13w"] = f["price_lag1"] / mean13

        share1, share4, width4 = _similar_stores(cum_sold, t, pair_s, pair_u, len(stores), len(upcs), store_region)
        f["similar_bought1"], f["similar_bought4"] = share1[s, u], share4[s, u]
        f["region_width4"] = width4[s, u]

        f["store_trips_lag1"] = store_trips[s, t - 1]
        f["store_trips_mean4"] = _window(cum_trips, t, 4)[s] / 4
        f["store_products_mean4"] = _window(cum_store_products, t, 4)[s] / 4
        f["units"] = units[idx, t]                                  # target
        blocks.append(pd.DataFrame(f))

    table = pd.concat(blocks, ignore_index=True)
    table = table.merge(pairs, on="pid", how="left")
    table = table.merge(tx.groupby("store")["geography"].first().rename("region"), left_on="store",
                        right_index=True, how="left")
    table = table.merge(product_table(products).drop(columns="product_description"), on="upc", how="left")

    promo = causal.rename(columns={"feature_desc": "feature", "display_desc": "display"})[
        ["upc", "store", "week", "feature", "display"]].drop_duplicates(["upc", "store", "week"])
    table = table.merge(promo, on=["upc", "store", "week"], how="left")
    last = promo.assign(week=promo["week"] + 1).rename(
        columns={"feature": "feature_last_week", "display": "display_last_week"})
    table = table.merge(last, on=["upc", "store", "week"], how="left")
    for c in ["feature", "feature_last_week"]:
        table[c] = table[c].fillna("Not on Feature")
    for c in ["display", "display_last_week"]:
        table[c] = table[c].fillna("Not on Display")
    for c in CATEGORICAL:
        table[c] = table[c].astype("category")
    table["sold"] = (table["units"] > 0).astype(np.int8)
    return table


def load_table(rebuild=False):
    """The weekly table, cached as parquet in data/processed/ (not in git)."""
    path = CACHE / "weekly_table.parquet"
    if path.exists() and not rebuild:
        table = pd.read_parquet(path)
        for c in CATEGORICAL:
            table[c] = table[c].astype("category")
        return table
    table = build_table(*load_raw())
    CACHE.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


def split(table):
    """Training, validation and test rows, by target week."""
    w = table["week"]
    train = table[w < VALID_WEEKS.start]
    valid = table[w.isin(VALID_WEEKS)]
    test = table[w.isin(TEST_WEEKS)]
    return train, valid, test
