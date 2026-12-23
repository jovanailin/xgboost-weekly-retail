"""The list of products per store and week, and the scores of lists and quantities."""
from __future__ import annotations

import numpy as np

from .table import N_WEEKS

ALPHA = 1.5                       # list length = ALPHA * expected number of products sold
REGULAR_WEEKS = 13                # regular pair: sold in at least 13 of the previous 52 weeks
TOLERANCE = 1 / 3                 # a quantity is a hit if it misses by at most a third of the units sold


# ---------------------------------------------------------------- lists
def store_lists(df, p, alpha):
    """Per store and week: the list has alpha times the expected number of products sold
    (the sum of the probabilities p), filled with the products most likely to sell."""
    d = df[["store", "week"]].copy()
    d["p"] = p
    expected = d.groupby(["store", "week"])["p"].transform("sum")
    d["rank"] = d.groupby(["store", "week"])["p"].rank(ascending=False, method="first")
    return d["rank"] <= np.rint(alpha * expected)


def list_scores(sold, on_list):
    tp = int((sold & on_list).sum())
    return {"list size": int(on_list.sum()), "sold": int(sold.sum()),
            "precision": tp / max(int(on_list.sum()), 1), "recall": tp / max(int(sold.sum()), 1)}


# ---------------------------------------------------------------- quantities
def round_units(m):
    """Predicted mean -> whole units, at least 1."""
    return np.maximum(np.floor(np.asarray(m, float) + 0.5), 1)


def quantity_scores(units, predicted, scored):
    """Quantity scores over the rows in `scored` (pairs that were on the list and sold)."""
    y, q = np.asarray(units, float)[scored], np.asarray(predicted, float)[scored]
    hit = np.abs(q - y) <= TOLERANCE * y + 1e-9
    return {"pairs": int(len(y)), "hit_rate": float(hit.mean()), "hit_rate_units": float((hit * y).sum() / y.sum()),
            "wape": float(np.abs(q - y).sum() / y.sum()), "predicted_to_sold": float(q.sum() / y.sum())}


def pair_median52(tx, rows):
    """Baseline quantity: median units of the pair over its selling weeks in the 52 weeks before
    the target week (1 if there were none)."""
    w = tx.groupby(["store", "upc", "week"], as_index=False)["units"].sum()
    w = w[w["units"] > 0].merge(rows[["pid", "store", "upc"]].drop_duplicates("pid"), on=["store", "upc"])
    units = np.full((int(rows["pid"].max()) + 1, N_WEEKS + 1), np.nan, np.float32)
    units[w["pid"], w["week"]] = w["units"]
    out = np.ones(len(rows))
    weeks, pid = rows["week"].to_numpy(), rows["pid"].to_numpy()
    for t in np.unique(weeks):
        past = units[pid[weeks == t], max(t - 52, 1):t]
        some = ~np.isnan(past).all(axis=1)
        med = np.ones(len(past))
        med[some] = np.nanmedian(past[some], axis=1)
        out[weeks == t] = med
    return out
