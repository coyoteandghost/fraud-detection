import pandas as pd
import pytest
from features import build_model_frame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_transactions(*rows):
    defaults = dict(
        transaction_id=50001,
        account_id=1,
        amount_usd=100.0,
        failed_logins_24h=0,
    )
    records = []
    for overrides in rows:
        r = dict(defaults)
        r.update(overrides)
        records.append(r)
    return pd.DataFrame(records)


def make_accounts(*rows):
    defaults = dict(account_id=1, country="US", prior_chargebacks=0)
    if not rows:
        return pd.DataFrame([defaults])
    records = []
    for overrides in rows:
        r = dict(defaults)
        r.update(overrides)
        records.append(r)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Merge correctness
# ---------------------------------------------------------------------------

def test_account_columns_merged_onto_transactions():
    txs = make_transactions({"account_id": 1})
    accs = make_accounts({"account_id": 1, "country": "DE"})
    result = build_model_frame(txs, accs)
    assert "country" in result.columns
    assert result.iloc[0]["country"] == "DE"

def test_merge_matches_correct_account():
    txs = make_transactions({"account_id": 2, "amount_usd": 50})
    accs = make_accounts({"account_id": 1, "country": "US"}, {"account_id": 2, "country": "FR"})
    result = build_model_frame(txs, accs)
    assert result.iloc[0]["country"] == "FR"

def test_unmatched_account_produces_nan_not_crash():
    txs = make_transactions({"account_id": 99})
    accs = make_accounts({"account_id": 1})
    result = build_model_frame(txs, accs)
    assert len(result) == 1
    assert pd.isna(result.iloc[0]["country"])

def test_row_count_preserved_after_merge():
    txs = make_transactions({"account_id": 1}, {"account_id": 1}, {"account_id": 1})
    accs = make_accounts({"account_id": 1})
    result = build_model_frame(txs, accs)
    assert len(result) == 3


# ---------------------------------------------------------------------------
# is_large_amount feature
# ---------------------------------------------------------------------------

def test_is_large_amount_below_threshold_is_0():
    txs = make_transactions({"amount_usd": 999.99})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["is_large_amount"] == 0

def test_is_large_amount_at_threshold_is_1():
    txs = make_transactions({"amount_usd": 1000.00})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["is_large_amount"] == 1

def test_is_large_amount_above_threshold_is_1():
    txs = make_transactions({"amount_usd": 5000.00})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["is_large_amount"] == 1

def test_is_large_amount_is_integer():
    txs = make_transactions({"amount_usd": 200})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["is_large_amount"] in (0, 1)


# ---------------------------------------------------------------------------
# login_pressure feature
# ---------------------------------------------------------------------------

def test_login_pressure_zero_logins_is_none():
    txs = make_transactions({"failed_logins_24h": 0})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["login_pressure"] == "none"

def test_login_pressure_one_login_is_low():
    txs = make_transactions({"failed_logins_24h": 1})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["login_pressure"] == "low"

def test_login_pressure_two_logins_is_low():
    txs = make_transactions({"failed_logins_24h": 2})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["login_pressure"] == "low"

def test_login_pressure_three_logins_is_high():
    txs = make_transactions({"failed_logins_24h": 3})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["login_pressure"] == "high"

def test_login_pressure_many_logins_is_high():
    txs = make_transactions({"failed_logins_24h": 20})
    result = build_model_frame(txs, make_accounts())
    assert result.iloc[0]["login_pressure"] == "high"
