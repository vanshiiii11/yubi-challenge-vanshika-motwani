"""End-to-end simulation invariants: determinism, reconciliation, risk bounds, kill switch."""

from __future__ import annotations

from src.agent.avellaneda_stoikov import AdaptiveASAgent
from src.agent.baselines import AggressiveUndercutterAgent, InventorySkewAgent, LegacyV1Agent, NaiveFixedSpreadAgent
from src.agent.config import AgentConfig
from src.eval.metrics import compute_episode_metrics
from src.eval.runner import build_adapter
from src.interface.adapter import SimulatorAdapter
from src.interface.types import (
    AgentAccountState,
    AgentAction,
    BookSnapshot,
    OrderIntent,
    OrderType,
    Regime,
    Side,
    TimeInForce,
)
from src.risk.config import RiskConfig
from src.risk.manager import RiskManager
from src.sim.config import SimConfig
from src.sim.engine import ExchangeSimulator


def test_determinism_identical_trade_logs_and_pnl() -> None:
    sim_cfg = SimConfig(duration_sec=40.0)
    risk_cfg = RiskConfig()
    agent_cfg = AgentConfig()
    sim = ExchangeSimulator(sim_cfg)

    a1 = build_adapter(AdaptiveASAgent("adaptive_as", agent_cfg), sim_cfg, risk_cfg)
    r1 = sim.run(seed=12345, adapters=[a1])

    a2 = build_adapter(AdaptiveASAgent("adaptive_as", agent_cfg), sim_cfg, risk_cfg)
    r2 = sim.run(seed=12345, adapters=[a2])

    ep1 = r1.agent_results["adaptive_as"]
    ep2 = r2.agent_results["adaptive_as"]
    assert ep1.final_equity == ep2.final_equity
    assert ep1.account.cash == ep2.account.cash
    assert ep1.account.inventory_lots == ep2.account.inventory_lots
    assert ep1.fills == ep2.fills
    assert ep1.equity_curve == ep2.equity_curve


def test_multi_agent_tournament_determinism_and_reconciliation() -> None:
    sim_cfg = SimConfig(duration_sec=35.0, lot_size=2.0)
    risk_cfg = RiskConfig(max_abs_inventory_lots=15, max_notional=5000.0)
    sim = ExchangeSimulator(sim_cfg)

    def make_roster() -> list[SimulatorAdapter]:
        agents = [
            AdaptiveASAgent("adaptive_as", AgentConfig(max_abs_inventory_lots=15)),
            LegacyV1Agent("legacy_v1", max_abs_inventory_lots=15),
            AggressiveUndercutterAgent("undercutter", max_abs_inventory_lots=15),
            InventorySkewAgent("inv_skew", max_abs_inventory_lots=15),
            NaiveFixedSpreadAgent("naive", max_abs_inventory_lots=15),
        ]
        return [build_adapter(ag, sim_cfg, risk_cfg) for ag in agents]

    res1 = sim.run(seed=555, adapters=make_roster())
    res2 = sim.run(seed=555, adapters=make_roster())

    for aid, ep1 in res1.agent_results.items():
        ep2 = res2.agent_results[aid]
        assert ep1.final_equity == ep2.final_equity
        assert ep1.fills == ep2.fills

        # Recompute cash & inventory from scratch from fill log
        cash_check = 0.0
        inv_check = 0
        fee_check = 0.0
        for f in ep1.fills:
            notional = f.qty_lots * sim_cfg.lot_size * f.price
            if f.side is Side.BUY:
                cash_check -= notional + f.fee
                inv_check += f.qty_lots
            else:
                cash_check += notional - f.fee
                inv_check -= f.qty_lots
            fee_check += f.fee

        assert abs(cash_check - ep1.account.cash) < 1e-8
        assert inv_check == ep1.account.inventory_lots
        assert abs(fee_check - ep1.account.fees_paid) < 1e-8

        expected_pnl = cash_check + inv_check * sim_cfg.lot_size * ep1.final_mark_price
        assert abs(expected_pnl - ep1.final_equity) < 1e-8

        # Exact PnL decomposition identity
        m = compute_episode_metrics(res1, aid, max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots)
        reconstructed = m.spread_capture - m.adverse_selection_cost + m.inventory_pnl - m.net_fees
        assert abs(reconstructed - m.total_pnl) < 1e-8


def test_inventory_and_quote_bounds_under_adversarial_crisis_flow() -> None:
    sim_cfg = SimConfig(
        duration_sec=45.0,
        toxic_multiplier=3.5,
        informed_rate_multiplier=2.5,
        vol_multiplier=2.0,
    )
    sim_cfg = sim_cfg.model_copy(
        update={"fair_value": sim_cfg.fair_value.model_copy(update={"forced_regime": Regime.CRISIS})}
    )
    risk_cfg = RiskConfig(max_abs_inventory_lots=12, max_order_size_lots=4, max_drawdown=500.0)
    agent = AdaptiveASAgent("adaptive_as", AgentConfig(max_abs_inventory_lots=12))
    adapter = build_adapter(agent, sim_cfg, risk_cfg)
    res = ExchangeSimulator(sim_cfg).run(seed=77, adapters=[adapter])
    ep = res.agent_results["adaptive_as"]

    for pt in ep.equity_curve:
        assert abs(pt.inventory_lots) <= risk_cfg.max_abs_inventory_lots
    assert abs(ep.account.inventory_lots) <= risk_cfg.max_abs_inventory_lots


def test_kill_switch_in_live_simulation_stays_flat_afterwards() -> None:
    """Reckless dummy strategy loses beyond max_drawdown; RiskManager triggers kill switch and stays flat."""

    class RecklessAgent(NaiveFixedSpreadAgent):
        def _quote_from_snapshot(self, snap: BookSnapshot) -> list[AgentAction]:
            if snap.best_ask_ticks is None:
                return []
            # Repeatedly buy aggressively above ask to burn spread & take directional loss
            cid = self._next_cid("reckless")
            return [
                OrderIntent(
                    client_order_id=cid,
                    side=Side.BUY,
                    order_type=OrderType.MARKET,
                    qty_lots=4,
                    time_in_force=TimeInForce.IOC,
                )
            ]

    sim_cfg = SimConfig(duration_sec=30.0, vol_multiplier=2.5)
    risk_cfg = RiskConfig(max_drawdown=1.5, max_abs_inventory_lots=20, max_order_size_lots=4)
    agent = RecklessAgent("reckless")
    rm = RiskManager(risk_cfg)
    adapter = SimulatorAdapter(agent, rm, AgentAccountState("reckless"), sim_cfg.tick_size, sim_cfg.lot_size)
    res = ExchangeSimulator(sim_cfg).run(seed=19, adapters=[adapter])
    ep = res.agent_results["reckless"]

    assert ep.kill_switch_triggered
    assert ep.kill_switch_time is not None
    assert ep.account.inventory_lots == 0
    # After kill_switch_time + 0.25s (allowing flatten latency), inventory remains flat at 0
    post_kill_pts = [pt for pt in ep.equity_curve if pt.timestamp > ep.kill_switch_time + 0.25]
    assert len(post_kill_pts) > 0
    assert all(pt.inventory_lots == 0 for pt in post_kill_pts)
    assert all(
        f.timestamp <= ep.kill_switch_time + 0.25 for f in ep.fills
    )


def test_agent_never_quotes_crossed_or_outside_price_band() -> None:
    agent = AdaptiveASAgent("adaptive_as", AgentConfig())
    risk_cfg = RiskConfig(price_band_bps=120.0)
    rm = RiskManager(risk_cfg)
    acct = AgentAccountState("adaptive_as")
    adapter = SimulatorAdapter(agent, rm, acct, tick_size=0.01, lot_size=1.0)
    adapter.reset(seed=1)

    for step in range(40):
        px = 100.0 + (step % 5 - 2) * 0.15
        bb = int(round((px - 0.02) / 0.01))
        ba = int(round((px + 0.02) / 0.01))
        snap = BookSnapshot(
            timestamp=step * 0.1,
            sequence_id=step + 1,
            tick_size=0.01,
            lot_size=1.0,
            best_bid_ticks=bb,
            best_ask_ticks=ba,
            best_bid=bb * 0.01,
            best_ask=ba * 0.01,
            mid_price=0.5 * (bb + ba) * 0.01,
            spread_ticks=ba - bb,
        )
        actions = adapter.handle_book_update(snap)
        orders = [a for a in actions if isinstance(a, OrderIntent)]
        bids = [o.price_ticks for o in orders if o.side is Side.BUY and o.price_ticks is not None]
        asks = [o.price_ticks for o in orders if o.side is Side.SELL and o.price_ticks is not None]
        if bids and asks:
            assert max(bids) < min(asks)
        # No price-band violations emitted by AdaptiveASAgent itself
        assert not any(v.rule == "price_band" for v in rm.violations)
