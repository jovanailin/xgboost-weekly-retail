import numpy as np
import pandas as pd

from retailxgb import table as tb

KEYS = ["store", "upc", "week"]


def test_one_row_per_pair_and_week_after_its_first_sale(raw, table):
    tx = raw[0]
    assert not table.duplicated(KEYS).any()
    assert table["week"].between(tb.FIRST_TARGET_WEEK, tb.N_WEEKS).all()
    first = tx.groupby(["store", "upc"])["week"].min().rename("first_sale")
    with_first = table.merge(first, left_on=["store", "upc"], right_index=True)
    assert (with_first["first_sale"] < with_first["week"]).all()
    # every pair that has sold is a candidate in every later target week
    expected = sum(int((first < t).sum()) for t in range(tb.FIRST_TARGET_WEEK, tb.N_WEEKS + 1))
    assert len(table) == expected


def test_target_is_the_units_of_the_target_week(raw, table):
    weekly = raw[0].groupby(KEYS, as_index=False)["units"].sum().rename(columns={"units": "true_units"})
    merged = table.merge(weekly, on=KEYS, how="left")
    assert np.array_equal(merged["units"].to_numpy(), merged["true_units"].fillna(0).to_numpy())
    assert np.array_equal(table["sold"].to_numpy(), (table["units"] > 0).to_numpy().astype(np.int8))


def test_all_features_are_in_the_table(table):
    assert len(tb.FEATURES) == 37 and len(set(tb.FEATURES)) == 37
    assert set(tb.FEATURES) <= set(table.columns)
    assert "units" not in tb.FEATURES and "sold" not in tb.FEATURES and "weeks_sold52" not in tb.FEATURES


def test_features_do_not_see_the_target_week_or_later(raw, table):
    """Scramble every sale from week t on. The features of target week t must not change."""
    tx, products, causal = raw
    t = 70
    rng = np.random.default_rng(1)
    late = (tx["week"] >= t).to_numpy()
    scrambled = tx.copy()
    scrambled.loc[late, "store"] = rng.permutation(scrambled.loc[late, "store"].to_numpy())
    scrambled.loc[late, "units"] = rng.integers(1, 9, late.sum())
    scrambled.loc[late, "dollar_sales"] = rng.uniform(1, 30, late.sum()).round(2)
    scrambled.loc[late, "basket"] = rng.integers(0, 500, late.sum())
    scrambled["geography"] = 1 + scrambled["store"] % 2
    other = tb.build_table(scrambled, products, causal)

    columns = tb.FEATURES + ["weeks_sold52"]
    a = table[table["week"] == t].sort_values(KEYS).reset_index(drop=True)
    b = other[other["week"] == t].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[KEYS + columns], b[KEYS + columns])
    assert not a["units"].equals(b["units"])        # the target did change, so the check can fail


def test_split_is_by_time(table):
    train, valid, test = tb.split(table)
    assert len(train) + len(valid) + len(test) == len(table)
    assert train["week"].max() < valid["week"].min() <= valid["week"].max() < test["week"].min()
    assert sorted(test["week"].unique()) == list(tb.TEST_WEEKS)
