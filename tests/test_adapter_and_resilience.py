"""Tests for ExternalTournamentAdapter (event & poll modes), multi-tick/fee configs, and malformed data."""

from __future__ import annotations

import math

import pytest

from src.agent.avellaneda_stoikov import AdaptiveASAgent
from src.agent.config import AgentConfig
from src.eval.runner import build_adapter
from src.interface.adapter import ExternalTournamentAdapter
from src.interface.types import (
    AgentAction,
    BookLevel,
    BookSnapshot,
    CancelAllIntent,
    FillEvent,
    OrderIntent,
    Side,
    TradeEvent,
)
from src.risk.config import RiskConfig
from src.risk.manager import RiskManager
from src.sim.config import FeeConfig, SimConfig
from src.sim.engine import ExchangeSimulator


class _DummyExternalAdapter(ExternalTournamentAdapter):
    def decode_book_message(self, raw_msg: dict) -> BookSnapshot:
        bb = int(round(raw_msg["bid"] / self.tick_size))
        ba = int(round(raw_msg["ask"] / self.tick_size))
        return BookSnapshot(
            timestamp=raw_msg["ts"],
            sequence_id=raw_msg["seq"],
            tick_size=self.tick_size,
            lot_size=self.lot_size,
            best_bid_ticks=bb,
            best_ask_ticks=ba,
            best_bid=bb * self.tick_size,
            best_ask=ba * self.tick_size,
            mid_price=0.5 * (bb + ba) * self.tick_size,
            spread_ticks=ba - bb,
            bid_levels=(BookLevel(bb, bb * self.tick_size, 5, 1),),
            ask_levels=(BookLevel(ba, ba * self.tick_size, 5, 1),),
        )

    def decode_trade_message(self, raw_msg: dict) -> TradeEvent:
        px_t = int(round(raw_msg["px"] / self.tick_size))
        return TradeEvent(raw_msg["ts"], 1, px_t, raw_msg["px"], raw_msg["qty"], raw_msg["side"])

    def decode_fill_message(self, raw_msg: dict) -> FillEvent:
        px_t = int(round(raw_msg["px"] / self.tick_size))
        return FillEvent(
            timestamp=raw_msg["ts"],
            order_id=1,
            client_order_id="c1",
            side=raw_msg["side"],
            price_ticks=px_t,
            price=raw_msg["px"],
            qty_lots=raw_msg["qty"],
            remaining_lots=0,
            fee=0.0,
            is_maker=True,
            mid_at_fill=raw_msg["px"],
        )

    def encode_action(self, action: AgentAction) -> dict:
        return {"kind": action.kind, "raw": repr(action)}


def test_external_adapter_event_and_poll_modes() -> None:
    sent: list[dict] = []
    agent = AdaptiveASAgent("ext", AgentConfig())
    agent.reset(seed=1, context={"tick_size": 0.01, "lot_size": 1.0, "max_abs_inventory_lots": 10})
    adapter = _DummyExternalAdapter(
        agent=agent,
        risk_manager=RiskManager(RiskConfig(max_abs_inventory_lots=10)),
        tick_size=0.01,
        lot_size=1.0,
        send_fn=sent.append,
    )

    # Event-driven callback
    adapter.on_raw_book({"ts": 0.1, "seq": 1, "bid": 99.98, "ask": 100.02})
    assert any(m["kind"] == "ORDER" for m in sent)

    # Poll-style step()
    snap = adapter.decode_book_message({"ts": 0.2, "seq": 2, "bid": 99.99, "ask": 100.03})
    actions = adapter.step(snap)
    assert isinstance(actions, list)
    assert all(isinstance(a, (OrderIntent, CancelAllIntent)) or a.kind == "CANCEL" for a in actions)


@pytest.mark.parametrize("tick_size", [0.01, 0.05, 1.0])
@pytest.mark.parametrize("maker_fee_bps", [-0.5, 0.5])
def test_agent_runs_across_tick_sizes_and_fees(tick_size: float, maker_fee_bps: float) -> None:
    sim_cfg = SimConfig(
        duration_sec=15.0,
        tick_size=tick_size,
        lot_size=1.0,
        fees=FeeConfig(maker_fee_bps=maker_fee_bps, taker_fee_bps=2.0),
    )
    risk_cfg = RiskConfig(max_abs_inventory_lots=15)
    agent = AdaptiveASAgent("hero", AgentConfig())
    adapter = build_adapter(agent, sim_cfg, risk_cfg)
    res = ExchangeSimulator(sim_cfg).run(seed=4000, adapters=[adapter])
    ep = res.agent_results["hero"]
    assert math.isfinite(ep.final_equity)
    assert abs(ep.account.inventory_lots) <= risk_cfg.max_abs_inventory_lots


def test_agent_degrades_safely_on_malformed_or_missing_data() -> None:
    agent = AdaptiveASAgent("safe", AgentConfig())
    agent.reset(seed=1)

    # Valid initial book -> places quotes
    good = BookSnapshot(
        timestamp=0.1,
        sequence_id=1,
        tick_size=0.01,
        lot_size=1.0,
        best_bid_ticks=9998,
        best_ask_ticks=10002,
        best_bid=99.98,
        best_ask=100.02,
        mid_price=100.00,
        spread_ticks=4,
    )
    acts0 = agent.on_book_update(good)
    assert any(isinstance(a, OrderIntent) for a in acts0)

    # Malformed NaN mid_price -> pulls quotes, does not crash
    bad_nan = BookSnapshot(
        timestamp=0.2,
        sequence_id=2,
        tick_size=0.01,
        lot_size=1.0,
        best_bid_ticks=9998,
        best_ask_ticks=10002,
        best_bid=99.98,
        best_ask=100.02,
        mid_price=float("nan"),
        spread_ticks=4,
    )
    acts1 = agent.on_book_update(bad_nan)
    assert any(isinstance(a, CancelAllIntent) for a in acts1)

    # Crossed / zero-tick / None / NaN trade & timer -> no crash, stays flat
    assert agent.on_book_update(None) == []  # type: ignore[arg-type]
    assert agent.on_trade(TradeEvent(0.3, 1, 100, float("nan"), 1, Side.BUY)) == []
    assert agent.on_fill(FillEvent(0.3, 1, "c1", Side.BUY, 100, -1.0, 1, 0, 0.0, True, 100.0)) == []
    assert agent.on_timer(float("nan")) == []


def test_one_sided_and_empty_book_pin_no_quotes_and_no_state_update() -> None:
    agent = AdaptiveASAgent("pin", AgentConfig())
    agent.reset(seed=1)

    good = BookSnapshot(
        timestamp=1.0,
        sequence_id=1,
        tick_size=0.01,
        lot_size=1.0,
        best_bid_ticks=9998,
        best_ask_ticks=10002,
        best_bid=99.98,
        best_ask=100.02,
        mid_price=100.00,
        spread_ticks=4,
        bid_levels=(BookLevel(9998, 99.98, 5, 1),),
        ask_levels=(BookLevel(10002, 100.02, 5, 1),),
    )
    acts0 = agent.on_book_update(good)
    assert any(isinstance(a, OrderIntent) for a in acts0)
    prev_book_time = agent._last_book_time
    prev_ofi = agent.tox_mon.ofi_ewma

    # One-sided book: places no quotes, pulls existing, does not update _last_book_time or tox_mon
    one_sided = BookSnapshot(
        timestamp=2.0,
        sequence_id=2,
        tick_size=0.01,
        lot_size=1.0,
        best_bid_ticks=9998,
        best_ask_ticks=None,
        best_bid=99.98,
        best_ask=None,
        mid_price=None,
        spread_ticks=None,
        bid_levels=(BookLevel(9998, 99.98, 8, 1),),
        ask_levels=(),
    )
    acts1 = agent.on_book_update(one_sided)
    assert not any(isinstance(a, OrderIntent) for a in acts1)
    assert agent._last_book_time == prev_book_time
    assert agent.tox_mon.ofi_ewma == prev_ofi

    # Empty book: places no quotes, does not update _last_book_time or tox_mon
    empty = BookSnapshot(
        timestamp=3.0,
        sequence_id=3,
        tick_size=0.01,
        lot_size=1.0,
        best_bid_ticks=None,
        best_ask_ticks=None,
        best_bid=None,
        best_ask=None,
        mid_price=None,
        spread_ticks=None,
    )
    acts2 = agent.on_book_update(empty)
    assert not any(isinstance(a, OrderIntent) for a in acts2)
    assert agent._last_book_time == prev_book_time
    assert agent.tox_mon.ofi_ewma == prev_ofi
