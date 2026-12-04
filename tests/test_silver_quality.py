"""Standalone pandas tests for the Silver integration rules.

The functions below mirror the PySpark logic in 02_silver_transformation.ipynb
so the rules can be checked locally without a Spark cluster. If you change a
rule in the notebook, change its mirror here too.

Run with:  pytest tests/
"""

import pandas as pd
import pytest

CLOSED_STAGES = ("Won", "Lost")


# --- Pandas mirrors of the notebook rules ----------------------------------


def clean_product(product: pd.Series) -> pd.Series:
    """Rule 1: 'GTXPro' -> 'GTX Pro', otherwise trim whitespace."""
    return product.where(product != "GTXPro", "GTX Pro").str.strip()


def clean_sector(sector: pd.Series) -> pd.Series:
    """Rule 2: fix the upstream 'technolgy' typo."""
    return sector.replace({"technolgy": "technology"})


def parent_account(accounts: pd.DataFrame) -> pd.Series:
    """Rule 4: coalesce(subsidiary_of, account)."""
    return accounts["subsidiary_of"].fillna(accounts["account"])


def dq_status(pipeline: pd.DataFrame) -> pd.Series:
    """Rule 3 (as implemented in the notebook): classify null accounts by stage."""
    missing = pipeline["account"].isna()
    closed = pipeline["deal_stage"].isin(CLOSED_STAGES)
    status = pd.Series("VALID", index=pipeline.index)
    status[missing & ~closed] = "OPEN_UNASSIGNED_ACCOUNT"
    status[missing & closed] = "INVALID_MISSING_ACCOUNT"
    return status


def closed_deal_violations(df: pd.DataFrame) -> pd.DataFrame:
    """Rule 3 (requirement): Won/Lost deals must have account and close_value."""
    closed = df["deal_stage"].isin(CLOSED_STAGES)
    incomplete = df["account"].isna() | df["close_value"].isna()
    return df[closed & incomplete]


# --- Fixtures ---------------------------------------------------------------


@pytest.fixture
def pipeline() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "opportunity_id": ["O1", "O2", "O3", "O4", "O5", "O6"],
            "deal_stage": ["Won", "Lost", "Engaging", "Prospecting", "Won", "Lost"],
            "account": ["Acme", "Betasoft", None, None, None, "Acme"],
            "close_value": [1000.0, 0.0, None, None, 550.0, None],
        }
    )


@pytest.fixture
def accounts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "account": ["Acme", "Acme Labs", "Betasoft"],
            "sector": ["technolgy", "technology", "retail"],
            "subsidiary_of": [None, "Acme", None],
        }
    )


# --- Rule 1: product normalization -----------------------------------------


def test_gtxpro_normalized_to_gtx_pro():
    raw = pd.Series(["GTXPro", "GTX Pro", "MG Special"])
    assert clean_product(raw).tolist() == ["GTX Pro", "GTX Pro", "MG Special"]


def test_product_whitespace_trimmed():
    raw = pd.Series(["  GTX Basic ", "GTX Plus Pro"])
    assert clean_product(raw).tolist() == ["GTX Basic", "GTX Plus Pro"]


def test_cleaned_products_all_match_catalog():
    catalog = {"GTX Pro", "GTX Basic", "MG Special"}
    raw = pd.Series(["GTXPro", " GTX Basic", "MG Special"])
    assert set(clean_product(raw)) <= catalog


# --- Rule 2: sector typo ----------------------------------------------------


def test_technolgy_typo_fixed(accounts):
    cleaned = clean_sector(accounts["sector"])
    assert "technolgy" not in cleaned.values
    assert cleaned.tolist() == ["technology", "technology", "retail"]


def test_other_sectors_untouched():
    raw = pd.Series(["retail", "medical", "Technolgy"])
    # Only the exact lower-case typo is mapped, matching the notebook.
    assert clean_sector(raw).tolist() == ["retail", "medical", "Technolgy"]


# --- Rule 3: stage-aware null handling --------------------------------------


def test_dq_status_classifies_by_stage(pipeline):
    assert dq_status(pipeline).tolist() == [
        "VALID",
        "VALID",
        "OPEN_UNASSIGNED_ACCOUNT",
        "OPEN_UNASSIGNED_ACCOUNT",
        "INVALID_MISSING_ACCOUNT",
        "VALID",
    ]


def test_open_deals_may_have_null_account_and_value(pipeline):
    open_deals = pipeline[~pipeline["deal_stage"].isin(CLOSED_STAGES)]
    assert closed_deal_violations(open_deals).empty


def test_closed_deals_missing_account_or_value_flagged(pipeline):
    violations = closed_deal_violations(pipeline)
    # O5: Won with no account. O6: Lost with no close_value.
    assert violations["opportunity_id"].tolist() == ["O5", "O6"]


def test_zero_close_value_is_not_null(pipeline):
    # A Lost deal with close_value 0 is complete, not a violation.
    assert "O2" not in closed_deal_violations(pipeline)["opportunity_id"].values


# --- Rule 4: parent_account rollup ------------------------------------------


def test_subsidiary_rolls_up_to_parent(accounts):
    parents = dict(zip(accounts["account"], parent_account(accounts)))
    assert parents["Acme Labs"] == "Acme"


def test_independent_account_is_its_own_parent(accounts):
    parents = dict(zip(accounts["account"], parent_account(accounts)))
    assert parents["Acme"] == "Acme"
    assert parents["Betasoft"] == "Betasoft"


def test_parent_account_never_null(accounts):
    assert parent_account(accounts).notna().all()
