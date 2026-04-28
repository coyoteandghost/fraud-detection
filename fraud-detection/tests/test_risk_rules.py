import pytest
from risk_rules import label_risk, score_transaction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clean_tx(**overrides):
    """Return a minimal zero-risk transaction, optionally overriding fields."""
    base = {
        "device_risk_score": 0,
        "is_international": 0,
        "amount_usd": 0,
        "velocity_24h": 0,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def test_clean_transaction_scores_zero():
    assert score_transaction(clean_tx()) == 0


# ---------------------------------------------------------------------------
# Device risk signal
# ---------------------------------------------------------------------------

def test_device_risk_below_40_adds_nothing():
    assert score_transaction(clean_tx(device_risk_score=39)) == 0

def test_device_risk_mid_tier_adds_10():
    assert score_transaction(clean_tx(device_risk_score=40)) == 10
    assert score_transaction(clean_tx(device_risk_score=69)) == 10

def test_device_risk_high_tier_adds_25():
    assert score_transaction(clean_tx(device_risk_score=70)) == 25
    assert score_transaction(clean_tx(device_risk_score=100)) == 25


# ---------------------------------------------------------------------------
# International signal
# ---------------------------------------------------------------------------

def test_domestic_adds_nothing():
    assert score_transaction(clean_tx(is_international=0)) == 0

def test_international_adds_15():
    assert score_transaction(clean_tx(is_international=1)) == 15


# ---------------------------------------------------------------------------
# Amount signal
# ---------------------------------------------------------------------------

def test_amount_below_500_adds_nothing():
    assert score_transaction(clean_tx(amount_usd=499.99)) == 0

def test_amount_mid_tier_adds_10():
    assert score_transaction(clean_tx(amount_usd=500)) == 10
    assert score_transaction(clean_tx(amount_usd=999.99)) == 10

def test_amount_high_tier_adds_25():
    assert score_transaction(clean_tx(amount_usd=1000)) == 25
    assert score_transaction(clean_tx(amount_usd=5000)) == 25


# ---------------------------------------------------------------------------
# Velocity signal
# ---------------------------------------------------------------------------

def test_velocity_below_3_adds_nothing():
    assert score_transaction(clean_tx(velocity_24h=2)) == 0

def test_velocity_mid_tier_adds_5():
    assert score_transaction(clean_tx(velocity_24h=3)) == 5
    assert score_transaction(clean_tx(velocity_24h=5)) == 5

def test_velocity_high_tier_adds_20():
    assert score_transaction(clean_tx(velocity_24h=6)) == 20
    assert score_transaction(clean_tx(velocity_24h=20)) == 20


# ---------------------------------------------------------------------------
# Failed logins signal
# ---------------------------------------------------------------------------

def test_failed_logins_below_2_adds_nothing():
    assert score_transaction(clean_tx(failed_logins_24h=1)) == 0

def test_failed_logins_mid_tier_adds_10():
    assert score_transaction(clean_tx(failed_logins_24h=2)) == 10
    assert score_transaction(clean_tx(failed_logins_24h=4)) == 10

def test_failed_logins_high_tier_adds_20():
    assert score_transaction(clean_tx(failed_logins_24h=5)) == 20
    assert score_transaction(clean_tx(failed_logins_24h=10)) == 20


# ---------------------------------------------------------------------------
# Prior chargebacks signal
# ---------------------------------------------------------------------------

def test_no_prior_chargebacks_adds_nothing():
    assert score_transaction(clean_tx(prior_chargebacks=0)) == 0

def test_one_prior_chargeback_adds_5():
    assert score_transaction(clean_tx(prior_chargebacks=1)) == 5

def test_two_or_more_prior_chargebacks_adds_20():
    assert score_transaction(clean_tx(prior_chargebacks=2)) == 20
    assert score_transaction(clean_tx(prior_chargebacks=10)) == 20


# ---------------------------------------------------------------------------
# Score clamping
# ---------------------------------------------------------------------------

def test_score_cannot_exceed_100():
    # All signals firing: 25+15+25+20+20+20 = 125 → clamped to 100
    tx = clean_tx(
        device_risk_score=90,
        is_international=1,
        amount_usd=2000,
        velocity_24h=10,
        failed_logins_24h=6,
        prior_chargebacks=3,
    )
    assert score_transaction(tx) == 100

def test_score_cannot_go_below_zero():
    # clean transaction has no signals that could go negative; score stays 0
    assert score_transaction(clean_tx()) == 0


# ---------------------------------------------------------------------------
# Label thresholds — exact boundary values
# ---------------------------------------------------------------------------

def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"

def test_label_boundary_29_is_low():
    assert label_risk(29) == "low"

def test_label_boundary_30_is_medium():
    assert label_risk(30) == "medium"

def test_label_boundary_59_is_medium():
    assert label_risk(59) == "medium"

def test_label_boundary_60_is_high():
    assert label_risk(60) == "high"


# ---------------------------------------------------------------------------
# Combined / integration-style cases
# ---------------------------------------------------------------------------

def test_large_amount_adds_risk():
    tx = clean_tx(amount_usd=1200)
    assert score_transaction(tx) >= 25

def test_worst_case_transaction_is_high_risk():
    tx = clean_tx(
        device_risk_score=90,
        is_international=1,
        amount_usd=2000,
        velocity_24h=10,
        failed_logins_24h=6,
        prior_chargebacks=3,
    )
    assert label_risk(score_transaction(tx)) == "high"

def test_genuinely_clean_transaction_is_low_risk():
    assert label_risk(score_transaction(clean_tx())) == "low"

def test_multiple_mid_signals_accumulate():
    # device mid (10) + amount mid (10) + velocity mid (5) = 25 → low (just under medium)
    tx = clean_tx(device_risk_score=50, amount_usd=600, velocity_24h=4)
    assert score_transaction(tx) == 25

def test_international_plus_high_velocity_tips_to_medium():
    # international (15) + velocity high (20) = 35 → medium
    tx = clean_tx(is_international=1, velocity_24h=6)
    assert score_transaction(tx) == 35
    assert label_risk(35) == "medium"
