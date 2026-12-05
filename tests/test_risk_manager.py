"""Unit, invariant, and property-based tests for RiskManager."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.interface.types import (
    AgentAccountState,
    BookSnapshot,
    OrderIntent,
    OrderType,
    Side,
    TimeInForce,
)
from src.risk.config import RiskConfig
from src.risk.manager import RiskManager


def _make_snap(ts: float, bid_ticks: int = 9999, ask_ticks: int = 10001) -> BookSnapshot:
    return BookSnapshot(
        timestamp=ts,
        sequence_id=1,
        tick_size=0.01,
        lot_size=1.0,
        best_bid_ticks=bid_ticks,
        best_ask_ticks=ask_ticks,
        best_bid=bid_ticks * 0.01,
        best_ask=ask_ticks * 0.01,
        mid_price=0.5 * (bid_ticks + ask_ticks) * 0.01,
        spread_ticks=ask_ticks - bid_ticks,
    )


def test_inventory_clipping_accounts_for_open_and_pending_orders() -> None:
    cfg = RiskConfig(max_abs_inventory_lots=10, max_order_size_lots=5, max_open_orders=8)
    rm = RiskManager(cfg)
    acct = AgentAccountState(trader_id="mm")
    acct.inventory_lots = 4
    acct.open_orders[1] = (Side.BUY, 9999, 3)

    snap = _make_snap(1.0)
    # Remaining buy room is 10 - (4 + 3) = 3 lots; submitting 5 must clip to 3
    out = rm.evaluate_actions(
        timestamp=1.0,
        actions=[OrderIntent("c1", Side.BUY, OrderType.LIMIT, 5, price_ticks=9999)],
        account=acct,
        snapshot=snap,
        tick_size=0.01,
        lot_size=1.0,
    )
    assert len(out) == 1
    assert isinstance(out[0], OrderIntent)
    assert out[0].qty_lots == 3
    assert any(v.rule == "max_abs_inventory" and v.disposition == "CLIPPED" for v in rm.violations)

    # Subsequent buy at same instant has 0 room left -> REJECTED
    out2 = rm.evaluate_actions(
        timestamp=1.01,
        actions=[OrderIntent("c2", Side.BUY, OrderType.LIMIT, 2, price_ticks=9998)],
        account=acct,
        snapshot=snap,
        tick_size=0.01,
        lot_size=1.0,
    )
    assert out2 == []
    assert any(v.rule == "max_abs_inventory" and v.disposition == "REJECTED" for v in rm.violations)


def test_price_band_and_crossed_quote_guard() -> None:
    cfg = RiskConfig(price_band_bps=100.0)
    rm = RiskManager(cfg)
    acct = AgentAccountState(trader_id="mm")
    snap = _make_snap(1.0, 9999, 10001)  # mid = 100.00 -> band [9900, 10100]

    actions = [
        OrderIntent("far_low", Side.BUY, OrderType.LIMIT, 1, price_ticks=9800),
        OrderIntent("far_high", Side.SELL, OrderType.LIMIT, 1, price_ticks=10200),
        OrderIntent("good_bid", Side.BUY, OrderType.LIMIT, 1, price_ticks=10000),
        OrderIntent("crossed_ask", Side.SELL, OrderType.LIMIT, 1, price_ticks=10000),
    ]
    out = rm.evaluate_actions(1.0, actions, acct, snap, 0.01, 1.0)
    assert len(out) == 1
    assert isinstance(out[0], OrderIntent)
    assert out[0].client_order_id == "good_bid"
    rules = {v.rule for v in rm.violations}
    assert "price_band" in rules
    assert "crossed_quote_guard" in rules


def test_kill_switch_triggers_cancels_flattens_and_stays_flat() -> None:
    cfg = RiskConfig(max_drawdown=20.0, max_order_size_lots=5, max_abs_inventory_lots=10)
    rm = RiskManager(cfg)
    acct = AgentAccountState(trader_id="mm")
    acct.open_orders[101] = (Side.BUY, 9999, 2)

    # Establish peak equity = +10.0
    acct.cash = 10.0
    rm.evaluate_actions(1.0, [], acct, _make_snap(1.0), 0.01, 1.0)
    assert not rm.kill_switch_active

    # Lose 25.0 -> equity = -15.0, drawdown = 25.0 >= 20.0, holding +4 lots
    acct.inventory_lots = 4
    acct.cash = -415.0  # -415 + 4*100 = -15.0
    out = rm.evaluate_actions(
        2.0,
        [OrderIntent("new_quote", Side.BUY, OrderType.LIMIT, 2, price_ticks=9999)],
        acct,
        _make_snap(2.0),
        0.01,
        1.0,
    )
    assert rm.kill_switch_active
    # Emits CancelAllIntent + MARKET SELL flatten of 4 lots, and blocks new_quote
    assert any(a.kind == "CANCEL_ALL" for a in out)
    flatten_orders = [a for a in out if isinstance(a, OrderIntent)]
    assert len(flatten_orders) == 1
    assert flatten_orders[0].side is Side.SELL
    assert flatten_orders[0].order_type is OrderType.MARKET
    assert flatten_orders[0].qty_lots == 4
    assert all(a.client_order_id != "new_quote" for a in flatten_orders)

    # Simulate flatten filling -> inventory = 0
    acct.pending_orders.clear()
    acct.open_orders.clear()
    acct.inventory_lots = 0
    acct.cash = -15.0

    # Any future orders are rejected and agent stays flat
    out2 = rm.evaluate_actions(
        3.0,
        [OrderIntent("after_kill", Side.SELL, OrderType.LIMIT, 1, price_ticks=10001)],
        acct,
        _make_snap(3.0),
        0.01,
        1.0,
    )
    assert out2 == []
    assert acct.inventory_lots == 0


@settings(max_examples=60, deadline=None)
@given(
    orders=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=3.0),
            st.sampled_from([Side.BUY, Side.SELL]),
            st.integers(min_value=1, max_value=20),
            st.integers(min_value=9500, max_value=10500),
        ),
        min_size=10,
        max_size=80,
    )
)
def test_hypothesis_rate_size_and_inventory_limits_never_violated(orders: list[tuple]) -> None:
    cfg = RiskConfig(
        max_abs_inventory_lots=15,
        max_notional=2000.0,
        max_order_size_lots=4,
        max_open_orders=6,
        max_message_rate_per_sec=10,
        price_band_bps=200.0,
    )
    rm = RiskManager(cfg)
    acct = AgentAccountState(trader_id="mm")
    snap = _make_snap(0.0, 9999, 10001)
    sent_times: list[float] = []

    sorted_orders = sorted(orders, key=lambda x: x[0])
    for idx, (ts, side, qty, px) in enumerate(sorted_orders):
        # Clear old pending occasionally to simulate exchange execution at random
        if idx % 3 == 0 and acct.pending_orders:
            cid, (pside, pqty) = acct.pending_orders.popitem()
            acct.inventory_lots += pside.sign * pqty
            acct.cash -= pside.sign * pqty * 100.0

        approved = rm.evaluate_actions(
            timestamp=ts,
            actions=[OrderIntent(f"c_{idx}", side, OrderType.LIMIT, qty, price_ticks=px, time_in_force=TimeInForce.GTC)],
            account=acct,
            snapshot=snap,
            tick_size=0.01,
            lot_size=1.0,
        )
        for act in approved:
            sent_times.append(ts)
            if isinstance(act, OrderIntent):
                assert 1 <= act.qty_lots <= cfg.max_order_size_lots
                if act.order_type is OrderType.LIMIT:
                    assert 9800 <= (act.price_ticks or 0) <= 10200

        # Check sliding 1s message rate
        recent = [t for t in sent_times if ts - 1.0 < t <= ts]
        assert len(recent) <= cfg.max_message_rate_per_sec

        # Check worst-case inventory bound
        worst_long = acct.inventory_lots + acct.open_buy_lots() + acct.pending_buy_lots()
        worst_short = -acct.inventory_lots + acct.open_sell_lots() + acct.pending_sell_lots()
        assert worst_long <= cfg.max_abs_inventory_lots
        assert worst_short <= cfg.max_abs_inventory_lots
        assert abs(acct.inventory_lots) <= cfg.max_abs_inventory_lots
