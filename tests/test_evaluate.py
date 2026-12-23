import numpy as np
import pandas as pd

from retailxgb import evaluate as ev


def test_list_length_is_alpha_times_the_expected_number_sold():
    df = pd.DataFrame({"store": [1] * 5 + [2] * 4, "week": 97})
    p = np.array([0.9, 0.1, 0.6, 0.3, 0.1,      # store 1 expects 2.0 products
                  0.2, 0.5, 0.05, 0.05])        # store 2 expects 0.8
    on_list = ev.store_lists(df, p, alpha=1.5).to_numpy()
    assert on_list[:5].tolist() == [True, False, True, True, False]      # 3 products, the most likely ones
    assert on_list[5:].tolist() == [False, True, False, False]           # 1 product
    assert ev.store_lists(df, p, alpha=1.0).sum() == 2 + 1


def test_list_scores():
    sold = np.array([True, True, False, False, True])
    on_list = np.array([True, False, True, False, True])
    s = ev.list_scores(sold, on_list)
    assert s["list size"] == 3 and s["sold"] == 3
    assert s["precision"] == 2 / 3 and s["recall"] == 2 / 3


def test_round_units_gives_whole_units_and_at_least_one():
    assert ev.round_units([0.2, 1.4, 1.5, 2.5, 3.49]).tolist() == [1, 1, 2, 3, 3]


def test_a_hit_misses_by_at_most_a_third_of_the_units_sold():
    units = np.array([1, 2, 3, 6, 6, 9])
    predicted = np.array([2, 2, 4, 8, 9, 6])
    s = ev.quantity_scores(units, predicted, np.ones(6, bool))
    # hits: 2 of 2, 4 of 3, 8 of 6 and 6 of 9; misses: 2 of 1 and 9 of 6
    assert s["hit_rate"] == 4 / 6
    assert s["hit_rate_units"] == (2 + 3 + 6 + 9) / 27
    assert s["predicted_to_sold"] == 31 / 27
    only_sold_on_list = np.array([True, True, False, False, False, False])
    assert ev.quantity_scores(units, predicted, only_sold_on_list)["pairs"] == 2


def test_pair_median_uses_the_52_weeks_before_the_target_week():
    tx = pd.DataFrame({"store": 1, "upc": 7, "week": [10, 60, 70, 80, 97], "units": [50, 1, 2, 9, 100]})
    rows = pd.DataFrame({"pid": [0, 0, 1], "store": [1, 1, 2], "upc": [7, 7, 7], "week": [97, 98, 97]})
    median = ev.pair_median52(tx, rows)
    assert median.tolist() == [2, 5.5, 1]      # weeks 45-96: 1, 2, 9; weeks 46-97: 1, 2, 9, 100; no sales: 1
