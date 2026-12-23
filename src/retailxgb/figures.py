"""Figures and numbers of the blog post, from the stored models.

    python -m retailxgb.figures                  # the models stored under the tag blog-v1
    python -m retailxgb.figures --tag my-tag

Writes the PNG files to reports/figures/ and every number the post quotes to
reports/results.json. Everything is measured on the test weeks (97-104) unless said otherwise.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from . import evaluate as ev
from . import storage
from . import table as tb
from . import train as tr

REPORTS = tb.ROOT / "reports"
FIGURES = REPORTS / "figures"
TAG = "blog-v1"
BLUE, ORANGE, GREY, INK, INK2 = "#3b6ea5", "#c9733a", "#9aa5b1", "#1f2328", "#57606a"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlelocation": "left",
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})

LABELS = {
    "weeks_sold26": "Weeks with a sale, last 26", "weeks_sold13": "Weeks with a sale, last 13",
    "weeks_sold8": "Weeks with a sale, last 8", "weeks_sold4": "Weeks with a sale, last 4",
    "units_sum26": "Units sold, last 26 weeks", "units_sum13": "Units sold, last 13 weeks",
    "units_sum8": "Units sold, last 8 weeks", "units_sum4": "Units sold, last 4 weeks",
    "share_weeks_sold": "Share of weeks with a sale since the first one",
    "weeks_since_last_sale": "Weeks since the last sale", "similar_bought4": "Similar stores that sold it, last 4 weeks",
    "similar_bought1": "Similar stores that sold it, last week", "region_width4": "Stores in the region that sold it, last 4 weeks",
    "feature": "On the flyer in the target week", "display": "On display in the target week",
    "product_units_lag1": "Product's units in all stores, last week", "product_stores_lag1": "Stores that sold the product, last week",
    "store_products_mean4": "Products the store sells per week", "units_lag1": "Units sold last week",
    "units_when_sold26": "Mean units in weeks with a sale", "pair_age": "Weeks since the pair's first sale",
    "price_lag1": "Product's price last week", "brand": "Brand", "size_oz": "Package size",
}


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#e3e6ea", lw=0.8)
        ax.set_axisbelow(True)
    return ax


def pct(ax, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name):
    fig.savefig(FIGURES / name, facecolor="white")
    plt.close(fig)


def rmse(e, w=None):
    return float(np.sqrt(np.average(np.asarray(e, float) ** 2, weights=w)))


def main(tag=TAG):
    FIGURES.mkdir(parents=True, exist_ok=True)
    R = {}
    table = tb.load_table()
    tx, products, _ = tb.load_raw()
    pairs = table[["store", "upc"]].drop_duplicates()
    R["data"] = {
        "transactions": int(len(tx)), "stores": int(tx["store"].nunique()), "products": int(tx["upc"].nunique()),
        "weeks": int(tx["week"].max()), "pairs_in_table": int(len(pairs)), "table_rows": int(len(table)),
        "features": len(tb.FEATURES),
        "rows": {k: int(len(v)) for k, v in zip(("train", "valid", "test"), tb.split(table))},
        "sold_rate": {k: round(float(v["sold"].mean()), 4) for k, v in zip(("train", "valid", "test"), tb.split(table))},
    }
    top = (tx.groupby("upc")["units"].sum().sort_values(ascending=False).head(8).rename("units").reset_index()
             .merge(products, on="upc"))
    R["top_products"] = top[["product_description", "brand", "commodity", "product_size", "units"]].to_dict("records")
    by_commodity = tx.merge(products[["upc", "commodity"]], on="upc").groupby("commodity")["units"].sum()
    R["units_by_commodity"] = (by_commodity / by_commodity.sum()).round(3).to_dict()

    # ---- weekly units of a pair in a week with a sale
    pos = table.loc[table["sold"] == 1, "units"]
    dist = pos.clip(upper=6).value_counts(normalize=True).sort_index()
    R["units_when_sold"] = {"share": dist.round(4).to_dict(), "mean": round(float(pos.mean()), 3)}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(dist.index, dist.values, color=BLUE, width=0.7)
    for k, v in dist.items():
        ax.text(k, v + 0.012, f"{v:.0%}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(dist.index, [str(int(k)) if k < 6 else "6+" for k in dist.index])
    ax.set_xlabel("Units of a product sold in a store in a week (weeks with a sale)")
    ax.set_ylabel("Share of store-product weeks")
    ax.set_ylim(0, dist.max() * 1.15)
    pct(ax)
    style(ax)
    save(fig, "units_per_week.png")

    # ---- how often a pair sells next week, by its history (last 8 training weeks)
    h = table[table["week"].between(81, 88)]
    rate = h.groupby("weeks_sold52")["sold"].agg(["mean", "size"])
    rate = rate[rate["size"] >= 200]
    R["sell_rate_by_history"] = {int(k): round(float(v), 3) for k, v in rate["mean"].items() if k in (0, 1, 4, 13, 26, 39, 45)}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(rate.index, rate["mean"], color=BLUE, lw=2)
    ax.axvline(ev.REGULAR_WEEKS, color=INK2, lw=0.8)
    ax.text(ev.REGULAR_WEEKS + 0.8, 0.9, f"regular: {ev.REGULAR_WEEKS} weeks or more", fontsize=9, color=INK2, va="center")
    ax.set_xlabel("Weeks with a sale in the previous 52 weeks")
    ax.set_ylabel("Share of pairs that sold\nthe next week")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, rate.index.max())
    pct(ax)
    style(ax)
    save(fig, "sell_rate_by_history.png")
    del h

    # ---- models and predictions on the test weeks
    test = table[table["week"] >= tb.TEST_WEEKS.start].reset_index(drop=True)
    prior = table[(table["week"] < tb.TEST_WEEKS.start) & (table["sold"] == 1)].groupby("upc")["units"].mean()
    overall = float(table.loc[(table["week"] < tb.TEST_WEEKS.start) & (table["sold"] == 1), "units"].mean())
    del table
    clf, meta = storage.load_model("classifier", tag)
    reg, _ = storage.load_model("regression", tag)
    p, m = tr.predict(clf, test), tr.predict(reg, test)
    y = test["units"].to_numpy(float)
    sold = test["sold"].to_numpy() == 1
    regular = test["weeks_sold52"].to_numpy() >= ev.REGULAR_WEEKS
    R["classifier"] = {
        "trees": meta["trees"], "auc": round(float(roc_auc_score(sold, p)), 4), "logloss": round(float(log_loss(sold, p)), 4),
        "logloss_constant": round(float(log_loss(sold, np.full(len(p), R["data"]["sold_rate"]["train"]))), 4),
        "expected_to_sold": round(float(p.sum() / sold.sum()), 4),
        "expected_to_sold_by_week": (pd.Series(p).groupby(test["week"]).sum() / pd.Series(sold).groupby(test["week"]).sum()).round(3).to_dict(),
    }

    # calibration
    bins = np.clip((p * 10).astype(int), 0, 9)
    cal = pd.DataFrame({"p": p, "y": sold}).groupby(bins).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    R["calibration"] = cal.round(4).to_dict("records")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    ax.text(0.60, 0.53, "predicted = observed", color=INK2, fontsize=8.5, rotation=42, rotation_mode="anchor")
    ax.plot(cal["p"], cal["y"], "o-", color=BLUE, lw=2, ms=6, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlabel("Predicted probability of a sale")
    ax.set_ylabel("Share of pairs that sold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    pct(ax, "x")
    pct(ax, "y")
    style(ax, "both")
    save(fig, "calibration.png")

    # ---- lists: K = alpha * expected number of products sold, per store and week
    keys = [test["store"], test["week"]]
    expected = pd.Series(p).groupby(keys).transform("sum").to_numpy()
    rank_model = pd.Series(p).groupby(keys).rank(ascending=False, method="first").to_numpy()
    often = (test["weeks_sold13"] + 1e-4 * test["units_sum13"])
    rank_rule = often.groupby(keys).rank(ascending=False, method="first").to_numpy()

    def scores(on, mask=None):
        mask = np.ones(len(on), bool) if mask is None else mask
        return {"recall": round(float(on[mask & sold].mean()), 4), "precision": round(float(sold[mask & on].mean()), 4),
                "list_share": round(float((mask & on).sum() / on.sum()), 4)}

    curve = []
    for a in np.round(np.arange(0.5, 3.01, 0.1), 1):
        k = np.rint(a * expected)
        curve.append({"alpha": float(a), "model": scores(rank_model <= k), "rule": scores(rank_rule <= k),
                      "share_of_candidates": round(float((rank_model <= k).mean()), 4)})
    R["list_curve"] = curve
    k = np.rint(ev.ALPHA * expected)
    on, on_rule = rank_model <= k, rank_rule <= k
    groups = {"regular": regular, "irregular": ~regular, "all": None}
    R["list"] = {"alpha": ev.ALPHA, "model": {g: scores(on, mk) for g, mk in groups.items()},
                 "rule": {g: scores(on_rule, mk) for g, mk in groups.items()},
                 "list_size": int(on.sum()), "candidates": int(len(on)), "sold": int(sold.sum()),
                 "per_store_week": {"candidates": round(float(len(on) / test.groupby(["store", "week"]).ngroups), 1),
                                    "on_list": round(float(on.sum() / test.groupby(["store", "week"]).ngroups), 1),
                                    "sold": round(float(sold.sum() / test.groupby(["store", "week"]).ngroups), 1)}}

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for name, color, label in (("rule", ORANGE, "Rule: sold most often in the last 13 weeks"), ("model", BLUE, "XGBoost classifier")):
        ax.plot([c[name]["recall"] for c in curve], [c[name]["precision"] for c in curve], color=color, lw=2, label=label)
    for a, dx, dy in ((1.0, 8, 6), (1.5, 8, 6), (2.0, 8, 6), (3.0, -4, 10)):
        c = next(c for c in curve if c["alpha"] == a)
        ax.plot(c["model"]["recall"], c["model"]["precision"], "o", color=BLUE, ms=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"α = {a:g}", (c["model"]["recall"], c["model"]["precision"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("Share of the pairs that sold that were on the list (recall)")
    ax.set_ylabel("Share of the list\nthat sold (precision)")
    pct(ax, "x")
    pct(ax, "y")
    ax.legend(loc="lower left")
    style(ax, "both")
    save(fig, "list_tradeoff.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    names = ["Regular pairs", "Irregular pairs", "All pairs"]
    x, w = np.arange(3), 0.36
    for j, (name, color, label) in enumerate((("model", BLUE, "XGBoost classifier"), ("rule", ORANGE, "Rule: sold most often in the last 13 weeks"))):
        vals = [R["list"][name][g]["recall"] for g in ("regular", "irregular", "all")]
        ax.bar(x + (j - 0.5) * (w + 0.03), vals, width=w, color=color, label=label)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 0.5) * (w + 0.03), v + 0.015, f"{v:.0%}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, names)
    ax.set_ylabel("Share of the pairs that sold\nthat were on the list")
    ax.set_ylim(0, 1.08)
    pct(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, columnspacing=1.5, handlelength=1.2)
    style(ax)
    save(fig, "list_by_group.png")

    # ---- who carries the sales: regular and irregular pairs, and first sales
    wk = tx[tx["week"] >= tb.TEST_WEEKS.start].groupby(["store", "upc", "week"], as_index=False).agg(
        units=("units", "sum"), dollars=("dollar_sales", "sum"), baskets=("basket", "nunique"))
    wk = wk[wk["units"] > 0].merge(test.assign(regular=regular)[["store", "upc", "week", "regular"]], on=["store", "upc", "week"], how="left")
    wk["group"] = wk["regular"].map({True: "regular", False: "irregular"}).fillna("first sale")
    share = wk.groupby("group").agg(sales=("units", "size"), units=("units", "sum"), dollars=("dollars", "sum"))
    R["groups"] = {"share_of": (share / share.sum()).round(4).to_dict(), "regular_share_of_candidates": round(float(regular.mean()), 4),
                   "sell_rate": {"regular": round(float(sold[regular].mean()), 4), "irregular": round(float(sold[~regular].mean()), 4)}}

    # ---- quantity, on the pairs that were on the list and sold
    f = sold & on
    w26 = np.nan_to_num((test["units_sum26"] * test["price_lag1"]).to_numpy(float))
    pr = test["upc"].map(prior).fillna(overall).to_numpy(float)
    median = np.ones(len(test))
    median[sold] = ev.pair_median52(tx, test[sold])
    cand = {
        "xgboost": m,
        "pair_median_52_weeks": median,
        "pair_mean_26_weeks": test["units_when_sold26"].fillna(pd.Series(pr)).to_numpy(float),
        "pair_mean_shrunk": ((test["units_sum26"] + 8 * pr) / (test["weeks_sold26"] + 8)).to_numpy(float),
        "always_1": np.ones(len(test)),
        "best_constant": np.full(len(test), y[f].mean()),
    }

    def quantity(q, mask):
        e, yy, r = (q - y)[mask], y[mask], ev.round_units(q)[mask]
        hit = np.abs(r - yy) <= ev.TOLERANCE * yy + 1e-9
        return {"rmse": round(rmse(e), 3), "wrmse": round(rmse(e, w26[mask]), 3), "hit_units": round(float((hit * yy).sum() / yy.sum()), 4),
                "hit_sales": round(float(hit.mean()), 4), "wape": round(float(np.abs(r - yy).sum() / yy.sum()), 4),
                "predicted_to_sold": round(float(q[mask].sum() / yy.sum()), 4)}

    R["quantity"] = {"pairs": int(f.sum()), "mean_units": round(float(y[f].mean()), 3),
                     "on_list_and_sold": {n: quantity(q, f) for n, q in cand.items()},
                     "large": {"share_of_sales": round(float((y[f] >= 6).mean()), 4),
                               "share_of_squared_error": round(float((((m - y) ** 2)[f & (y >= 6)]).sum() / ((m - y) ** 2)[f].sum()), 4)}}
    # noise floor: a model that knows every pair's true mean, with shoppers arriving at random
    lines = tx[(tx["week"] < tb.TEST_WEEKS.start) & (tx["units"] > 0)].groupby(["basket", "upc"])["units"].sum()
    mx, vx = float(lines.mean()), float(lines.var())
    a = np.maximum(m / mx, 1.0001)
    grid = np.linspace(1e-4, 80, 400000)
    lam = np.interp(a, grid / (1 - np.exp(-grid)), grid)
    var = a * vx + a * (1 + lam - a) * mx ** 2
    baskets = test.merge(wk[["store", "upc", "week", "baskets"]], on=["store", "upc", "week"], how="left")["baskets"].to_numpy(float)
    ok = f & ~np.isnan(baskets)
    R["quantity"]["noise"] = {"units_per_basket": round(mx, 3), "one_unit_share": round(float((lines == 1).mean()), 4),
                              "floor_rmse": round(float(np.sqrt(var[f].mean())), 3),
                              "corr_units_baskets": round(float(np.corrcoef(y[ok], baskets[ok])[0, 1]), 3)}

    q = R["quantity"]["on_list_and_sold"]
    rows = [("One number for every pair\n(the best constant)", q["best_constant"]["rmse"], GREY),
            ("Pair's median, last 52 weeks", q["pair_median_52_weeks"]["rmse"], ORANGE),
            ("Pair's mean, last 26 weeks", q["pair_mean_26_weeks"]["rmse"], ORANGE),
            ("Pair's mean, pulled towards\nthe product's mean", q["pair_mean_shrunk"]["rmse"], ORANGE),
            ("XGBoost regression", q["xgboost"]["rmse"], BLUE),
            ("Estimated floor: a model that\nknows every pair's true mean", R["quantity"]["noise"]["floor_rmse"], GREY)]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    yy = np.arange(len(rows))[::-1]
    for yi, (name, v, color) in zip(yy, rows):
        ax.plot([v], [yi], "o", color=color, ms=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(yy, [r[0] for r in rows])
    lo, hi = min(r[1] for r in rows), max(r[1] for r in rows)
    ax.set_xlim(lo - 0.05, hi + 0.07)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("RMSE in units (lower is better)")
    style(ax, "x")
    ax.grid(axis="y", color="#e3e6ea", lw=0.8)
    save(fig, "quantity_rmse.png")

    # ---- both models together: expected units = probability x quantity, on every candidate
    chain = {"p_times_m": p * m, "mean_13_weeks": test["units_sum13"].to_numpy(float) / 13,
             "last_week": test["units_lag1"].to_numpy(float)}
    R["chain"] = {"units_sold": float(y.sum()), "sum_p_times_m": round(float((p * m).sum())), "sum_m_on_list": round(float(m[on].sum())),
                  "rmse": {n: round(rmse(v - y), 3) for n, v in chain.items()},
                  "wrmse": {n: round(rmse(v - y, w26), 3) for n, v in chain.items()}}

    # ---- what the classifier uses
    gain = pd.Series(clf.get_score(importance_type="total_gain"))
    gain = (gain / gain.sum()).sort_values(ascending=False)
    R["importance"] = gain.round(4).head(15).to_dict()
    topg = gain.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh(np.arange(len(topg)), topg.values, color=BLUE, height=0.62)
    for i, v in enumerate(topg.values):
        ax.text(v + 0.006, i, f"{v:.0%}", va="center", fontsize=9, color=INK)
    ax.set_yticks(np.arange(len(topg)), [LABELS.get(n, n) for n in topg.index])
    ax.set_xlabel("Share of the classifier's total gain")
    ax.set_xlim(0, topg.max() * 1.15)
    pct(ax, "x")
    style(ax, "x")
    save(fig, "feature_importance.png")

    # ---- thumbnail: the list trade-off without small print
    fig, ax = plt.subplots(figsize=(5.84, 3.3))
    for name, color in (("rule", ORANGE), ("model", BLUE)):
        ax.plot([c[name]["recall"] for c in curve], [c[name]["precision"] for c in curve], color=color, lw=3)
    c = next(c for c in curve if c["alpha"] == ev.ALPHA)
    ax.plot(c["model"]["recall"], c["model"]["precision"], "o", color=BLUE, ms=11, markeredgecolor="white", markeredgewidth=2)
    ax.text(0.47, 0.33, "simple rule", color=INK, fontsize=12)
    ax.text(0.72, 0.52, "XGBoost", color=INK, fontsize=12)
    ax.set_xlabel("Sales caught by the list", fontsize=12)
    ax.set_ylabel("List that sold", fontsize=12)
    pct(ax, "x")
    pct(ax, "y")
    style(ax, "both")
    fig.savefig(FIGURES / "thumbnail.png", facecolor="white", dpi=160, bbox_inches=None)
    plt.close(fig)

    (REPORTS / "results.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=TAG, help="tag of the stored models")
    main(ap.parse_args().tag)
