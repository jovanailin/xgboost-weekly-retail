"""Train the classifier and the regression, score them on the test weeks, and optionally
store them.

    python -m retailxgb.train                    # train and score, nothing is saved
    python -m retailxgb.train --select           # also choose the number of trees again (weeks 89-96)
    python -m retailxgb.train --save blog-v1     # train, score and store both models under a tag

Both models are XGBoost. The number of trees was chosen by early stopping on the
validation weeks; the final models are trained on the training and validation weeks.
"""
import argparse
import json
import subprocess
import time

import numpy as np
import xgboost as xgb

from . import evaluate as ev
from . import storage
from . import table as tb

COMMON = dict(min_child_weight=20, subsample=0.8, colsample_bytree=0.8, tree_method="hist", seed=0)
CLASSIFIER = dict(COMMON, objective="binary:logistic", eval_metric="logloss", eta=0.2, max_depth=8)
REGRESSION = dict(COMMON, objective="count:poisson", eval_metric="poisson-nloglik", eta=0.1, max_depth=6)
CLASSIFIER_TREES, REGRESSION_TREES = 69, 95


def fit(params, data, target, trees, valid=None):
    """Train with a fixed number of trees or, with validation rows, with early stopping."""
    d = xgb.QuantileDMatrix(data[tb.FEATURES], data[target], enable_categorical=True)
    if valid is None:
        return xgb.train(params, d, trees)
    v = xgb.QuantileDMatrix(valid[tb.FEATURES], valid[target], ref=d, enable_categorical=True)
    return xgb.train(params, d, 3000, evals=[(v, "valid")], early_stopping_rounds=50, verbose_eval=False)


def predict(model, data):
    return model.predict(xgb.DMatrix(data[tb.FEATURES], enable_categorical=True))


def list_report(test, on_list):
    sold = test["sold"].to_numpy() == 1
    regular = test["weeks_sold52"].to_numpy() >= ev.REGULAR_WEEKS
    out = {}
    for name, m in (("all", np.ones(len(test), bool)), ("regular", regular), ("irregular", ~regular)):
        out[name] = {k: round(v, 4) for k, v in ev.list_scores(sold[m], on_list[m]).items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--select", action="store_true", help="choose the number of trees again on the validation weeks")
    ap.add_argument("--save", metavar="TAG", help="store both models under this tag")
    args = ap.parse_args()
    t0 = time.time()
    say = lambda *a: print(f"[{time.time() - t0:4.0f}s]", *a, flush=True)

    table = tb.load_table()
    say("table ready:", len(table), "rows")
    train, valid, test = tb.split(table)
    trees_c, trees_r = CLASSIFIER_TREES, REGRESSION_TREES
    if args.select:
        trees_c = fit(CLASSIFIER, train, "sold", None, valid).best_iteration + 1
        trees_r = fit(REGRESSION, train[train["sold"] == 1], "units", None, valid[valid["sold"] == 1]).best_iteration + 1
        say("trees chosen:", trees_c, trees_r)

    history = table[table["week"] < tb.TEST_WEEKS.start]       # training and validation weeks
    del table, train, valid
    classifier = fit(CLASSIFIER, history, "sold", trees_c)
    say("classifier trained")
    regression = fit(REGRESSION, history[history["sold"] == 1], "units", trees_r)
    say("regression trained")
    del history

    test = test.reset_index(drop=True)
    p, m = predict(classifier, test), predict(regression, test)
    q = ev.round_units(m)
    sold = test["sold"].to_numpy() == 1
    on_list = ev.store_lists(test, p, ev.ALPHA).to_numpy()

    # baseline list: products sold most often in the last 13 weeks, same length per store and week
    keys = [test["store"], test["week"]]
    size = np.rint(ev.ALPHA * test.assign(p=p).groupby(["store", "week"])["p"].transform("sum"))
    often = test["weeks_sold13"] + 1e-4 * test["units_sum13"]
    rule_list = (often.groupby(keys).rank(ascending=False, method="first") <= size).to_numpy()

    tx, _, _ = tb.load_raw()
    median = np.ones(len(test))
    median[sold] = ev.round_units(ev.pair_median52(tx, test[sold]))
    scored = sold & on_list                 # same denominator for every quantity: on the list and sold
    metrics = {
        "test_weeks": [tb.TEST_WEEKS.start, tb.TEST_WEEKS.stop - 1],
        "expected_to_sold_pairs": round(float(p.sum() / sold.sum()), 4),
        "list": {"model": list_report(test, on_list), "most_often_13_weeks": list_report(test, rule_list)},
        "quantity_on_list_and_sold": {
            name: {k: round(v, 4) for k, v in ev.quantity_scores(test["units"], x, scored).items()}
            for name, x in (("xgboost", q), ("pair_median_52_weeks", median), ("always_1", np.ones(len(test))))},
        "quantity_all_sold": {k: round(v, 4) for k, v in ev.quantity_scores(test["units"], q, sold).items()},
        "total_units": {"sold": float(test["units"].sum()), "sum_p_times_m": round(float((p * m).sum()), 0),
                        "sum_m_on_list": round(float(m[on_list].sum()), 0)},
    }
    print(json.dumps(metrics, indent=1))

    if args.save:
        git = lambda *a: subprocess.run(["git", *a], cwd=tb.ROOT, capture_output=True, text=True).stdout.strip()
        meta = {"data": "dunnhumby Carbo-Loading", "trained_on_weeks": [tb.FIRST_TARGET_WEEK, tb.TEST_WEEKS.start - 1],
                "features": tb.FEATURES, "alpha": ev.ALPHA, "regular_weeks": ev.REGULAR_WEEKS, "tolerance": ev.TOLERANCE,
                "xgboost": xgb.__version__, "git_commit": git("rev-parse", "HEAD"),
                "code_committed": not git("status", "--porcelain", "--", "src"),
                "test_metrics": metrics}
        storage.save_models({"classifier": (classifier, {**meta, "params": CLASSIFIER, "trees": trees_c}),
                             "regression": (regression, {**meta, "params": REGRESSION, "trees": trees_r})}, args.save)
        sample = test.iloc[::500]
        for name, model in (("classifier", classifier), ("regression", regression)):
            copy, _ = storage.load_model(name, args.save)
            assert np.allclose(predict(copy, sample), predict(model, sample)), name
        say("stored under", args.save, "and checked: the stored models give the same predictions")
    say("done")


if __name__ == "__main__":
    main()
