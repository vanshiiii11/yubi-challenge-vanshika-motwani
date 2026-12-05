"""Unit, edge-case, and Hypothesis property-based tests for LimitOrderBook."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.interface.types import OrderType, Side, TimeInForce
from src.sim.latency import EventQueue
from src.sim.order_book import LimitOrderBook


def test_empty_and_one_sided_book() -> None:
    book = LimitOrderBook(tick_size=0.01, lot_size=1.0)
    snap = book.snapshot(0.0)
    assert snap.is_empty
    assert not snap.is_two_sided
    assert snap.mid_price is None
    assert snap.best_bid is None
    assert snap.best_ask is None

    # Market order on empty book does not crash and produces zero fills
    res = book.submit_order("t1", "c1", Side.BUY, OrderType.MARKET, 5, 0.1)
    assert res.accepted
    assert len(res.fills) == 0
    assert res.resting_lots == 0
    assert res.cancelled_lots == 5

    # One-sided book (bid only)
    book.submit_order("t1", "c2", Side.BUY, OrderType.LIMIT, 3, 0.2, price_ticks=10000)
    snap2 = book.snapshot(0.2)
    assert snap2.best_bid_ticks == 10000
    assert snap2.best_ask_ticks is None
    assert snap2.mid_price is None
    assert not snap2.is_two_sided
    book.check_invariants()


def test_wide_spread_and_tick_size_rounding() -> None:
    book = LimitOrderBook(tick_size=0.05, lot_size=2.0)
    assert book.price_to_ticks(100.03) == 2001
    assert book.ticks_to_price(2001) == 100.05

    book.submit_order("m1", "b1", Side.BUY, OrderType.LIMIT, 2, 0.1, price_ticks=1900)
    book.submit_order("m2", "a1", Side.SELL, OrderType.LIMIT, 2, 0.1, price_ticks=2100)
    snap = book.snapshot(0.1)
    assert snap.spread_ticks == 200
    assert snap.mid_price == 100.0
    book.check_invariants()


def test_price_time_priority_and_partial_fills() -> None:
    book = LimitOrderBook(tick_size=0.01, lot_size=1.0, maker_fee_bps=-0.5, taker_fee_bps=1.0)
    r1 = book.submit_order("m1", "c1", Side.SELL, OrderType.LIMIT, 4, 1.0, price_ticks=10005)
    r2 = book.submit_order("m2", "c2", Side.SELL, OrderType.LIMIT, 4, 1.1, price_ticks=10005)
    r3 = book.submit_order("m3", "c3", Side.SELL, OrderType.LIMIT, 4, 0.9, price_ticks=10004)

    # Aggressive buy of 6 lots: must fill m3 (4 lots @ 10004) first, then m1 (2 lots @ 10005)
    taker = book.submit_order("t1", "buy1", Side.BUY, OrderType.MARKET, 6, 1.2)
    assert len(taker.fills) == 2
    assert taker.fills[0].maker_order_id == r3.order_id
    assert taker.fills[0].qty_lots == 4
    assert taker.fills[0].price_ticks == 10004
    assert taker.fills[1].maker_order_id == r1.order_id
    assert taker.fills[1].qty_lots == 2
    assert taker.fills[1].maker_remaining_lots == 2

    # m1 still has 2 lots ahead of m2
    taker2 = book.submit_order("t1", "buy2", Side.BUY, OrderType.MARKET, 3, 1.3)
    assert len(taker2.fills) == 2
    assert taker2.fills[0].maker_order_id == r1.order_id
    assert taker2.fills[0].qty_lots == 2
    assert taker2.fills[1].maker_order_id == r2.order_id
    assert taker2.fills[1].qty_lots == 1
    book.check_invariants()


def test_self_trade_prevention_modes() -> None:
    # Mode 1: cancel_newest
    book = LimitOrderBook(stp_mode="cancel_newest")
    r_rest = book.submit_order("mm1", "bid1", Side.BUY, OrderType.LIMIT, 5, 1.0, price_ticks=10000)
    r_cross = book.submit_order("mm1", "ask1", Side.SELL, OrderType.LIMIT, 3, 1.1, price_ticks=10000)
    assert len(r_cross.fills) == 0
    assert r_cross.cancelled_lots == 3
    assert book.get_order(r_rest.order_id) is not None
    assert book.get_order(r_rest.order_id).remaining_lots == 5
    book.check_invariants()

    # Mode 2: cancel_oldest
    book2 = LimitOrderBook(stp_mode="cancel_oldest")
    r_rest2 = book2.submit_order("mm1", "bid1", Side.BUY, OrderType.LIMIT, 5, 1.0, price_ticks=10000)
    r_cross2 = book2.submit_order("mm1", "ask1", Side.SELL, OrderType.LIMIT, 3, 1.1, price_ticks=10000)
    assert len(r_cross2.fills) == 0
    assert book2.get_order(r_rest2.order_id) is None
    assert r_cross2.resting_lots == 3
    book2.check_invariants()


def test_cancel_before_and_after_fill_and_simultaneous_timestamps() -> None:
    book = LimitOrderBook()
    eq = EventQueue()
    eq.push(1.0, "O1", "first")
    eq.push(1.0, "O2", "second")
    eq.push(1.0, "O3", "third")
    popped = [eq.pop().payload for _ in range(3)]
    assert popped == ["first", "second", "third"]

    # Order placed, cancelled, then cancel arrives again (idempotent None)
    r1 = book.submit_order("mm1", "c1", Side.BUY, OrderType.LIMIT, 5, 1.0, price_ticks=9999)
    assert book.cancel_order("mm1", r1.order_id) is not None
    assert book.cancel_order("mm1", r1.order_id) is None

    # Order filled completely, then late cancel arrives -> returns None, no double fill
    r2 = book.submit_order("mm1", "c2", Side.BUY, OrderType.LIMIT, 5, 1.0, price_ticks=9999)
    fill_res = book.submit_order("taker", "s1", Side.SELL, OrderType.MARKET, 5, 1.1)
    assert sum(f.qty_lots for f in fill_res.fills) == 5
    assert book.cancel_order("mm1", r2.order_id) is None
    book.check_invariants()


@settings(max_examples=80, deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["t1", "t2", "t3"]),
            st.sampled_from(["LIMIT", "MARKET", "IOC", "POST_ONLY", "CANCEL"]),
            st.sampled_from([Side.BUY, Side.SELL]),
            st.integers(min_value=9990, max_value=10010),
            st.integers(min_value=1, max_value=10),
        ),
        min_size=10,
        max_size=120,
    )
)
def test_hypothesis_order_book_invariants_and_conservation(ops: list[tuple]) -> None:
    book = LimitOrderBook(tick_size=0.01, lot_size=1.0, maker_fee_bps=-0.2, taker_fee_bps=1.5)
    filled_by_maker_order: dict[int, int] = {}
    original_by_order: dict[int, int] = {}
    active_ids_by_trader: dict[str, list[int]] = {"t1": [], "t2": [], "t3": []}

    for step, (trader, kind, side, px, qty) in enumerate(ops):
        ts = step * 0.01
        if kind == "CANCEL":
            ids = active_ids_by_trader[trader]
            if ids:
                oid = ids.pop(0)
                book.cancel_order(trader, oid)
            book.check_invariants()
            continue

        otype = OrderType.MARKET if kind == "MARKET" else OrderType.LIMIT
        tif = TimeInForce.IOC if kind in ("MARKET", "IOC") else TimeInForce.GTC
        post_only = kind == "POST_ONLY"

        res = book.submit_order(
            trader_id=trader,
            client_order_id=f"c_{step}",
            side=side,
            order_type=otype,
            qty_lots=qty,
            timestamp=ts,
            price_ticks=px if otype is OrderType.LIMIT else None,
            time_in_force=tif,
            post_only=post_only,
        )
        if res.accepted:
            original_by_order[res.order_id] = qty
            filled_qty = sum(f.qty_lots for f in res.fills)
            # Quantity conservation on incoming order
            assert filled_qty + res.resting_lots + res.cancelled_lots == qty
            if res.resting_lots > 0:
                active_ids_by_trader[trader].append(res.order_id)

            for f in res.fills:
                assert f.qty_lots > 0
                assert f.maker_id != f.taker_id
                filled_by_maker_order[f.maker_order_id] = (
                    filled_by_maker_order.get(f.maker_order_id, 0) + f.qty_lots
                )
                # No double-fills: cumulative fills on resting order never exceed its original qty
                assert filled_by_maker_order[f.maker_order_id] <= original_by_order[f.maker_order_id]

        book.check_invariants()
