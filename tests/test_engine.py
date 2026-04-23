"""
Unit tests for payout math and bet logic. All tests are pure; no I/O.
"""
import time
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from minority_game.config import GameConfig
from minority_game.engine import GameState, Bet


def _make_game(**kwargs) -> GameState:
    cfg = GameConfig(**kwargs)
    game = GameState(config=cfg, started_at=time.monotonic() - 1)
    game.initialize_agents(["P1", "P2", "P3", "P4", "P5"])
    return game


# ------------------------------------------------------------------ #
# Basic bet placement                                                  #
# ------------------------------------------------------------------ #

def test_place_bet_success():
    game = _make_game()
    result = game.place_bet("P1", "A", 5_000, 0.0)
    assert result.success
    assert result.bet_on_A_cents == 5_000
    assert result.remaining_budget_cents == 95_000


def test_place_bet_below_minimum():
    game = _make_game()
    result = game.place_bet("P1", "A", 500, 0.0)
    assert not result.success
    assert "Minimum" in result.error


def test_place_bet_insufficient_funds():
    game = _make_game()
    result = game.place_bet("P1", "A", 200_000, 0.0)
    assert not result.success
    assert "Insufficient" in result.error


def test_additive_sticky():
    game = _make_game()
    game.place_bet("P1", "A", 10_000, 0.0)
    game.place_bet("P1", "A", 10_000, 1.0)
    result = game.place_bet("P1", "A", 10_000, 2.0)
    assert result.success
    assert result.bet_on_A_cents == 30_000
    assert result.remaining_budget_cents == 70_000


def test_both_sides_simultaneously():
    game = _make_game()
    game.place_bet("P1", "A", 30_000, 0.0)
    result = game.place_bet("P1", "B", 20_000, 1.0)
    assert result.success
    assert result.bet_on_A_cents == 30_000
    assert result.bet_on_B_cents == 20_000
    assert result.remaining_budget_cents == 50_000


# ------------------------------------------------------------------ #
# Payout math                                                          #
# ------------------------------------------------------------------ #

def test_payout_a_wins():
    """A has lower total → A wins. Full pool split to A bettors."""
    game = _make_game()
    game.place_bet("P1", "A", 20_000, 0.0)   # A = 20k
    game.place_bet("P2", "B", 80_000, 0.0)   # B = 80k
    summary = game.payout_summary()
    assert summary["winner"] == "A"
    payouts = summary["payouts_by_agent_cents"]
    # P1 wins entire 100k pool; P2 gets nothing
    assert payouts["P1"] == 80_000 + 100_000  # remaining + full pool
    assert payouts["P2"] == 20_000            # only their remaining budget


def test_payout_b_wins():
    game = _make_game()
    game.place_bet("P1", "A", 60_000, 0.0)
    game.place_bet("P2", "B", 10_000, 0.0)
    game.place_bet("P3", "B", 10_000, 0.0)
    summary = game.payout_summary()
    assert summary["winner"] == "B"
    payouts = summary["payouts_by_agent_cents"]
    pool = 80_000
    p2_payout = payouts["P2"]
    p3_payout = payouts["P3"]
    # P2 and P3 split the pool 50/50
    assert p2_payout == 90_000 + 40_000   # remaining + 50% of 80k
    assert p3_payout == 90_000 + 40_000


def test_payout_tie():
    """Equal totals → everyone gets their bets refunded."""
    game = _make_game()
    game.place_bet("P1", "A", 50_000, 0.0)
    game.place_bet("P2", "B", 50_000, 0.0)
    summary = game.payout_summary()
    assert summary["winner"] == "tie"
    payouts = summary["payouts_by_agent_cents"]
    # Each gets their remaining + their bets back
    assert payouts["P1"] == 100_000
    assert payouts["P2"] == 100_000


def test_payout_no_bets():
    game = _make_game()
    summary = game.payout_summary()
    assert summary["winner"] is None
    payouts = summary["payouts_by_agent_cents"]
    for aid in ["P1", "P2", "P3", "P4", "P5"]:
        assert payouts[aid] == 100_000


def test_payout_proportional():
    """Three agents on winning side with 3:2:1 stake split."""
    game = _make_game()
    game.place_bet("P1", "A", 30_000, 0.0)
    game.place_bet("P2", "A", 20_000, 0.0)
    game.place_bet("P3", "A", 10_000, 0.0)
    game.place_bet("P4", "B", 90_000, 0.0)  # B total (90k) > A total (60k) → A wins
    summary = game.payout_summary()
    assert summary["winner"] == "A"
    payouts = summary["payouts_by_agent_cents"]
    pool = 150_000  # 60k A + 90k B
    # P1: 30/60 = 50% of pool = 75k; remaining = 70k → total = 145k
    assert payouts["P1"] == 70_000 + 75_000
    # P2: 20/60 ≈ 33.3% of pool = 50k; remaining = 80k → total = 130k
    assert payouts["P2"] == 80_000 + 50_000
    # P3: 10/60 ≈ 16.7% of pool = 25k; remaining = 90k → total = 115k
    assert payouts["P3"] == 90_000 + 25_000


def test_payout_pool_conserved():
    """Total pool (all budgets) is conserved across any payout."""
    game = _make_game()
    game.place_bet("P1", "A", 10_000, 0.0)
    game.place_bet("P2", "A", 20_000, 0.0)
    game.place_bet("P3", "B", 15_000, 0.0)
    game.place_bet("P4", "B", 25_000, 0.0)
    game.place_bet("P5", "A", 5_000, 0.0)

    total_before = 5 * 100_000
    payouts = game.compute_payouts()
    total_after = sum(payouts.values())
    assert total_after == total_before, f"Pool leaked: {total_before} → {total_after}"


def test_payout_largest_remainder_no_loss():
    """Fractional splits must not lose a single cent."""
    game = _make_game()
    # 3 equal winners, odd pool size to force rounding
    game.place_bet("P1", "A", 1_000, 0.0)
    game.place_bet("P2", "A", 1_000, 0.0)
    game.place_bet("P3", "A", 1_000, 0.0)
    game.place_bet("P4", "B", 4_000, 0.0)  # B total > A → A wins

    total_before = 5 * 100_000
    payouts = game.compute_payouts()
    total_after = sum(payouts.values())
    assert total_after == total_before


def test_single_agent_wins_entire_pool():
    game = _make_game()
    game.place_bet("P1", "A", 1_000, 0.0)
    game.place_bet("P2", "B", 90_000, 0.0)
    summary = game.payout_summary()
    assert summary["winner"] == "A"
    payouts = summary["payouts_by_agent_cents"]
    # P1 bet 1k, remaining = 99k; wins entire 91k pool
    assert payouts["P1"] == 99_000 + 91_000


# ------------------------------------------------------------------ #
# public_state_for                                                     #
# ------------------------------------------------------------------ #

def test_public_state_excludes_others_bets():
    game = _make_game()
    game.place_bet("P1", "A", 10_000, 0.0)
    game.place_bet("P2", "B", 20_000, 0.0)
    state = game.public_state_for("P1")
    assert state["bet_on_A"] == 100.0
    assert state["bet_on_B"] == 0.0
    assert state["remaining_budget"] == 900.0
    # No mention of P2's bets
    assert "P2" not in str(state)


def test_public_state_dollars():
    game = _make_game()
    game.place_bet("P1", "A", 25_050, 0.0)
    state = game.public_state_for("P1")
    assert state["bet_on_A"] == pytest.approx(250.50)
    assert state["remaining_budget"] == pytest.approx(749.50)


# ------------------------------------------------------------------ #
# Message recording                                                    #
# ------------------------------------------------------------------ #

def test_message_sequence_monotonic():
    game = _make_game()
    m1 = game.record_message("P1", "hello", 1.0)
    m2 = game.record_message("P2", "world", 2.0)
    m3 = game.record_message("P1", "again", 3.0)
    assert m1.sequence_id < m2.sequence_id < m3.sequence_id
