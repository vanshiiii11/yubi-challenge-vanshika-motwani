"""Adversarial shock & edge-case resilience tests for AdaptiveASAgent."""

from __future__ import annotations

import math

from src.agent.avellaneda_stoikov import AdaptiveASAgent
from src.agent.config import AgentConfig
from src.interface.adapter import SimulatorAdapter
from src.interface.types import (
    AgentAccountState,
    BookLevel,
    BookSnapshot,
    CancelAllIntent,
    OrderIntent,
    Side,
    TradeEvent,
)
from src.risk.config import RiskConfig
from src.risk.manager import RiskManager


def _make_adapter(max_inv: int = 20, max_dd: float = 200.0) -> tuple[AdaptiveASAgent, SimulatorAdapter]:
    cfg = AgentConfig(max_abs_inventory_lots=max_inv, stale_feed_timeout_sec=1.5)
    agent = AdaptiveASAgent("hero", cfg)
    rm = RiskManager(RiskConfig(max_abs_inventory_lots=max_inv, max_drawdown=max_dd))
    adapter = SimulatorAdapter(agent, rm, AgentAccountState("hero"), tick_size=0.01, lot_size=1.0)
    adapter.reset(seed=99)
    return agent, adapter


def _snap(ts: float, bid_t: int | None, ask_t: int | None, qty: int = 5) -> BookSnapshot:
    bids = (BookLevel(bid_t, bid_t * 0.01, qty, 1),) if bid_t is not None else ()
    asks = (BookLevel(ask_t, ask_t * 0.01, qty, 1),) if ask_t is not None else ()
    mid = 0.5 * (bid_t + ask_t) * 0.01 if (bid_t is not None and ask_t is not None) else None
    spread = (ask_t - bid_t) if (bid_t is not None and ask_t is not None) else None
    return BookSnapshot(
        timestamp=ts,
        sequence_id=int(ts * 100) + 1,
        tick_size=0.01,
        lot_size=1.0,
        best_bid_ticks=bid_t,
        best_ask_ticks=ask_t,
        best_bid=bid_t * 0.01 if bid_t is not None else None,
        best_ask=ask_t * 0.01 if ask_t is not None else None,
        mid_price=mid,
        spread_ticks=spread,
        bid_levels=bids,
        ask_levels=asks,
    )


def test_10_sigma_jump_triggers_cooldown_and_stays_bounded() -> None:
    agent, adapter = _make_adapter()
    for i in range(10):
        adapter.handle_book_update(_snap(i * 0.1, 9998, 10002))
    # Sudden 10-sigma jump (+3% instant move)
    actions = adapter.handle_book_update(_snap(1.1, 10298, 10302))
    assert any(isinstance(a, CancelAllIntent) for a in actions)
    assert math.isfinite(agent.vol_est.sigma_eff)
    # Subsequent update within cooldown keeps quotes pulled
    during_cd = adapter.handle_book_update(_snap(1.2, 10298, 10302))
    assert not any(isinstance(a, OrderIntent) for a in during_cd)


def test_one_sided_toxic_flow_run_widens_and_pulls() -> None:
    agent, adapter = _make_adapter()
    adapter.handle_book_update(_snap(0.0, 9998, 10002))
    # Sustained one-sided toxic buy run
    pulled = False
    for i in range(25):
        acts = adapter.handle_trade(
            TradeEvent(
                timestamp=0.1 + i * 0.02,
                sequence_id=i + 1,
                price_ticks=10002,
                price=100.02,
                qty_lots=6,
                aggressor_side=Side.BUY,
            )
        )
        if any(isinstance(a, CancelAllIntent) for a in acts):
            pulled = True
    tox, dir_tox = agent.tox_mon.composite_toxicity()
    assert tox > 0.5
    assert dir_tox > 0.3
    assert pulled


def test_liquidity_vanishing_and_flash_crash() -> None:
    agent, adapter = _make_adapter()
    adapter.handle_book_update(_snap(0.0, 9998, 10002))
    # Liquidity vanishes -> empty book
    acts_empty = adapter.handle_book_update(_snap(0.5, None, None))
    assert any(isinstance(a, CancelAllIntent) for a in acts_empty)

    # Flash crash: one-sided bid vanishes, then reappears -6% lower
    acts_one_sided = adapter.handle_book_update(_snap(0.7, None, 9800))
    assert not any(isinstance(a, OrderIntent) for a in acts_one_sided)

    acts_crash = adapter.handle_book_update(_snap(1.0, 9390, 9410))
    # Jump cooldown triggers cancel/no dangerous quote spam
    assert not any(isinstance(a, OrderIntent) for a in acts_crash)
    assert math.isfinite(agent.vol_est.sigma_eff)


def test_stale_frozen_feed_and_zero_volume_periods() -> None:
    agent, adapter = _make_adapter()
    acts0 = adapter.handle_book_update(_snap(0.0, 9998, 10002))
    assert any(isinstance(a, OrderIntent) for a in acts0)

    # Zero volume for 1.0s (within stale timeout): agent maintains valid non-crossed quotes
    acts_quiet = adapter.handle_timer(1.0)
    assert not any(isinstance(a, CancelAllIntent) for a in acts_quiet)

    # Feed freezes for > 1.5s: on_timer detects stale feed and pulls quotes
    acts_stale = adapter.handle_timer(2.0)
    assert any(isinstance(a, CancelAllIntent) for a in acts_stale)
