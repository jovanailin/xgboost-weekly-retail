"""A small synthetic chain in the format of the dunnhumby files, so the tests need no download."""
import numpy as np
import pandas as pd
import pytest

from retailxgb import table as tb

STORES, PRODUCTS = 30, 40


def synthetic(seed=0, rows=20000):
    rng = np.random.default_rng(seed)
    upcs = 1000 + np.arange(PRODUCTS)
    tx = pd.DataFrame({
        "upc": rng.choice(upcs, rows),
        "store": rng.integers(1, STORES + 1, rows),
        "week": rng.integers(1, tb.N_WEEKS + 1, rows),
        "units": rng.integers(1, 5, rows),
        "basket": np.arange(rows),
    })
    tx["dollar_sales"] = (tx["units"] * rng.uniform(1, 3, rows)).round(2)
    tx["geography"] = 1 + tx["store"] % 2
    products = pd.DataFrame({
        "upc": upcs,
        "product_description": [f"PRODUCT {i}" for i in range(PRODUCTS)],
        "commodity": np.where(np.arange(PRODUCTS) % 2 == 0, "pasta", "pasta sauce"),
        "brand": [("Private Label" if i % 5 == 0 else f"Brand {i % 7}") for i in range(PRODUCTS)],
        "product_size": [f"{8 + 4 * (i % 4)} OZ" for i in range(PRODUCTS)],
    })
    promo = tx[tx["week"] >= 43].sample(600, random_state=seed)[["upc", "store", "week"]]
    causal = promo.assign(feature_desc="Interior Page Feature", display_desc="Rear End Cap")
    return tx, products, causal


@pytest.fixture(scope="session")
def raw():
    return synthetic()


@pytest.fixture(scope="session")
def table(raw):
    return tb.build_table(*raw)
