import pandas as pd
import pytest
from analyze_fraud import score_transactions, summarize_results


# ---------------------------------------------------------------------------
# Minimal shared fixtures
# ---------------------------------------------------------------------------

def make_accounts(**overrides):
    row = dict(
        account_id=1,
        country="US",
        prior_chargebacks=0,
        is_vip="N",
        kyc_level="full",
        account_age_days=365,
        signup_date="2024-01-01",
        customer_name="Test User",
    )
    row.update(overrides)
    return pd.DataFrame([row])


def make_transaction(**overrides):
    row = dict(
        transaction_id=1001,
        account_id=1,
        timestamp="2026-01-01 12:00:00",
        amount_usd=50.0,
        merchant_category="grocery",
        channel="web",
        device_risk_score=10,
        ip_country="US",
        is_international=0,
        velocity_24h=1,
        failed_logins_24h=0,
        chargeback_within_60d=0,
    )
    row.update(overrides)
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# score_transactions output shape and types
# ---------------------------------------------------------------------------

def test_score_transactions_adds_risk_score_column():
    txs = make_transaction()
    accs = make_accounts()
    result = score_transactions(txs, accs)
    assert "risk_score" in result.columns

def test_score_transactions_adds_risk_label_column():
    txs = make_transaction()
    accs = make_accounts()
    result = score_transactions(txs, accs)
    assert "risk_label" in result.columns

def test_risk_scores_within_valid_range():
    txs = pd.concat([
        make_transaction(device_risk_score=0, amount_usd=1, velocity_24h=0),
        make_transaction(device_risk_score=100, amount_usd=5000, velocity_24h=10,
                         is_international=1, failed_logins_24h=10),
    ], ignore_index=True)
    accs = make_accounts()
    result = score_transactions(txs, accs)
    assert result["risk_score"].between(0, 100).all()

def test_risk_labels_are_valid_values():
    txs = make_transaction()
    accs = make_accounts()
    result = score_transactions(txs, accs)
    assert set(result["risk_label"]).issubset({"low", "medium", "high"})

def test_row_count_unchanged_through_pipeline():
    txs = pd.concat([make_transaction(transaction_id=i) for i in range(5)], ignore_index=True)
    accs = make_accounts()
    result = score_transactions(txs, accs)
    assert len(result) == 5


# ---------------------------------------------------------------------------
# score_transactions scoring correctness
# ---------------------------------------------------------------------------

def test_high_risk_transaction_scores_high():
    txs = make_transaction(
        device_risk_score=80,
        is_international=1,
        amount_usd=2000,
        velocity_24h=8,
        failed_logins_24h=6,
    )
    accs = make_accounts(prior_chargebacks=2)
    result = score_transactions(txs, accs)
    assert result.iloc[0]["risk_label"] == "high"

def test_clean_transaction_scores_low():
    txs = make_transaction(
        device_risk_score=5,
        is_international=0,
        amount_usd=20,
        velocity_24h=1,
        failed_logins_24h=0,
    )
    accs = make_accounts(prior_chargebacks=0)
    result = score_transactions(txs, accs)
    assert result.iloc[0]["risk_label"] == "low"


# ---------------------------------------------------------------------------
# summarize_results correctness
# ---------------------------------------------------------------------------

def _scored_df(transactions, risk_scores):
    """Build a minimal scored DataFrame for summarize_results tests."""
    rows = []
    for i, (tx, score) in enumerate(zip(transactions, risk_scores)):
        from risk_rules import label_risk
        rows.append(dict(
            transaction_id=1000 + i,
            account_id=1,
            amount_usd=tx["amount_usd"],
            risk_score=score,
            risk_label=label_risk(score),
        ))
    return pd.DataFrame(rows)


def test_summarize_transaction_counts_per_label():
    scored = _scored_df(
        [{"amount_usd": 100}, {"amount_usd": 200}, {"amount_usd": 300}],
        [10, 10, 75],  # two low, one high
    )
    chargebacks = pd.DataFrame({"transaction_id": []})
    summary = summarize_results(scored, chargebacks)
    low_row = summary[summary["risk_label"] == "low"].iloc[0]
    high_row = summary[summary["risk_label"] == "high"].iloc[0]
    assert low_row["transactions"] == 2
    assert high_row["transactions"] == 1

def test_summarize_total_amount_per_label():
    scored = _scored_df(
        [{"amount_usd": 100}, {"amount_usd": 200}, {"amount_usd": 300}],
        [10, 10, 75],
    )
    chargebacks = pd.DataFrame({"transaction_id": []})
    summary = summarize_results(scored, chargebacks)
    low_row = summary[summary["risk_label"] == "low"].iloc[0]
    assert low_row["total_amount_usd"] == pytest.approx(300.0)

def test_summarize_avg_amount_per_label():
    scored = _scored_df(
        [{"amount_usd": 100}, {"amount_usd": 200}, {"amount_usd": 300}],
        [10, 10, 75],
    )
    chargebacks = pd.DataFrame({"transaction_id": []})
    summary = summarize_results(scored, chargebacks)
    low_row = summary[summary["risk_label"] == "low"].iloc[0]
    assert low_row["avg_amount_usd"] == pytest.approx(150.0)

def test_summarize_chargeback_count():
    scored = _scored_df(
        [{"amount_usd": 500}, {"amount_usd": 600}],
        [75, 75],
    )
    chargebacks = pd.DataFrame({"transaction_id": [1000]})  # first tx is a chargeback
    summary = summarize_results(scored, chargebacks)
    high_row = summary[summary["risk_label"] == "high"].iloc[0]
    assert high_row["chargebacks"] == 1

def test_summarize_chargeback_rate_calculation():
    scored = _scored_df(
        [{"amount_usd": 500}, {"amount_usd": 600}],
        [75, 75],
    )
    chargebacks = pd.DataFrame({"transaction_id": [1000]})
    summary = summarize_results(scored, chargebacks)
    high_row = summary[summary["risk_label"] == "high"].iloc[0]
    assert high_row["chargeback_rate"] == pytest.approx(0.5)

def test_summarize_zero_chargeback_rate_when_none():
    scored = _scored_df([{"amount_usd": 50}], [10])
    chargebacks = pd.DataFrame({"transaction_id": []})
    summary = summarize_results(scored, chargebacks)
    low_row = summary[summary["risk_label"] == "low"].iloc[0]
    assert low_row["chargeback_rate"] == pytest.approx(0.0)

def test_summarize_full_chargeback_rate_when_all_fraud():
    scored = _scored_df(
        [{"amount_usd": 500}, {"amount_usd": 600}],
        [75, 75],
    )
    chargebacks = pd.DataFrame({"transaction_id": [1000, 1001]})
    summary = summarize_results(scored, chargebacks)
    high_row = summary[summary["risk_label"] == "high"].iloc[0]
    assert high_row["chargeback_rate"] == pytest.approx(1.0)
