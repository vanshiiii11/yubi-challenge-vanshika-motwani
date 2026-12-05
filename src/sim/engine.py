"""Deterministic event-driven exchange simulator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.interface.adapter import SimulatorAdapter
from src.interface.types import (
    AgentAccountState,
    AgentAction,
    BookSnapshot,
    CancelAllIntent,
    CancelIntent,
    FillEvent,
    OrderAck,
    OrderIntent,
    OrderType,
    Regime,
    Side,
    TradeEvent,
)
from src.sim.config import SimConfig
from src.sim.fair_value import FairValueProcess
from src.sim.latency import EventQueue, LatencyModel
from src.sim.order_book import FillRecord, LimitOrderBook
from src.sim.traders import BackgroundFlowManager


@dataclass(frozen=True, slots=True)
class LoggedFill:
    """Internal simulator fill log entry including latent fair value for evaluation."""

    timestamp: float
    agent_id: str
    order_id: int
    client_order_id: str
    side: Side
    price_ticks: int
    price: float
    qty_lots: int
    fee: float
    is_maker: bool
    mid_at_fill: float | None
    fair_at_fill: float
    regime_at_fill: Regime


@dataclass(frozen=True, slots=True)
class EquityPoint:
    """Periodic mark-to-market snapshot for an agent."""

    timestamp: float
    mid_price: float
    fair_price: float
    equity: float
    cash: float
    inventory_lots: int
    regime: Regime


@dataclass(slots=True)
class AgentEpisodeResult:
    """Full simulation output for a single participating market-making agent."""

    agent_id: str
    account: AgentAccountState
    final_mark_price: float
    final_equity: float
    fills: list[LoggedFill] = field(default_factory=list)
    equity_curve: list[EquityPoint] = field(default_factory=list)
    decision_latencies_ns: list[int] = field(default_factory=list)
    risk_violations: list[Any] = field(default_factory=list)
    kill_switch_triggered: bool = False
    kill_switch_time: float | None = None


@dataclass(slots=True)
class SimulationResult:
    """Aggregate simulator run output across all agents and market timeline."""

    seed: int
    duration_sec: float
    tick_size: float
    lot_size: float
    dominant_regime: Regime
    regime_counts: dict[Regime, int]
    mid_series: list[tuple[float, float]]
    fair_series: list[tuple[float, float]]
    agent_results: dict[str, AgentEpisodeResult]
    total_events: int
    wall_time_sec: float


class ExchangeSimulator:
    """Event-driven exchange simulator supporting single and multi-agent runs."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config

    def run(
        self,
        seed: int,
        adapters: list[SimulatorAdapter],
    ) -> SimulationResult:
        """Run a deterministic episode with one or more ``SimulatorAdapter`` participants."""
        wall_start = time.perf_counter()

        root_ss = np.random.SeedSequence(seed)
        child_seeds = root_ss.spawn(4)
        fv_rng = np.random.default_rng(child_seeds[0])
        flow_rng = np.random.default_rng(child_seeds[1])
        latency_rng = np.random.default_rng(child_seeds[2])
        agent_seed_base = int(child_seeds[3].generate_state(1)[0])

        horizon_pad = self.config.traders.informed_horizon_sec + 10.0
        fair_value = FairValueProcess(
            config=self.config.fair_value,
            total_duration_sec=self.config.duration_sec + horizon_pad,
            rng=fv_rng,
            vol_multiplier=self.config.vol_multiplier,
        )
        book = LimitOrderBook(
            tick_size=self.config.tick_size,
            lot_size=self.config.lot_size,
            maker_fee_bps=self.config.fees.maker_fee_bps,
            taker_fee_bps=self.config.fees.taker_fee_bps,
            stp_mode=self.config.stp_mode,
        )
        latency = LatencyModel(self.config.latency, latency_rng)
        flow = BackgroundFlowManager(self.config, fair_value, flow_rng)
        queue = EventQueue()

        adapter_map: dict[str, SimulatorAdapter] = {}
        episode_results: dict[str, AgentEpisodeResult] = {}
        for idx, adapter in enumerate(adapters):
            aid = adapter.agent.agent_id
            if aid in adapter_map:
                raise ValueError(f"Duplicate agent_id: {aid}")
            adapter.account.cash = 0.0
            adapter.account.inventory_lots = 0
            adapter.account.fees_paid = 0.0
            adapter.account.realized_volume_lots = 0
            adapter.account.maker_volume_lots = 0
            adapter.account.taker_volume_lots = 0
            adapter.account.open_orders.clear()
            adapter.account.pending_orders.clear()
            adapter.account.client_to_exchange_id.clear()
            adapter.reset(
                seed=agent_seed_base + idx + 1,
                context={
                    "duration_sec": self.config.duration_sec,
                    "tick_size": self.config.tick_size,
                    "lot_size": self.config.lot_size,
                    "maker_fee_bps": self.config.fees.maker_fee_bps,
                    "taker_fee_bps": self.config.fees.taker_fee_bps,
                    "agent_latency_sec": self.config.latency.agent_latency_sec,
                    "feed_latency_sec": self.config.latency.feed_latency_sec,
                    "max_abs_inventory_lots": adapter.risk_manager.config.max_abs_inventory_lots,
                    "max_order_size_lots": adapter.risk_manager.config.max_order_size_lots,
                },
            )
            adapter_map[aid] = adapter
            episode_results[aid] = AgentEpisodeResult(
                agent_id=aid,
                account=adapter.account,
                final_mark_price=self.config.fair_value.initial_price,
                final_equity=0.0,
            )

        # Schedule initial events
        flow.schedule_initial_events(queue)
        queue.push(0.0, "SAMPLE_MARK", None)
        queue.push(self.config.timer_interval_sec, "AGENT_TIMER", None)
        queue.push(self.config.duration_sec + 1e-9, "END_SIM", None)

        last_valid_mid: float = self.config.fair_value.initial_price
        mid_series: list[tuple[float, float]] = []
        fair_series: list[tuple[float, float]] = []
        total_events = 0
        last_book_pub_seq = -1

        def current_mark(t_now: float) -> float:
            nonlocal last_valid_mid
            m = book.mid_price()
            if m is not None:
                last_valid_mid = m
                return m
            if book.last_trade_price is not None:
                return book.last_trade_price
            return last_valid_mid

        def publish_book(t_now: float) -> None:
            nonlocal last_book_pub_seq
            snap = book.snapshot(t_now, depth=self.config.snapshot_depth)
            if snap.sequence_id == last_book_pub_seq:
                return
            last_book_pub_seq = snap.sequence_id
            deliver_t = t_now + latency.sample_feed_delay()
            if deliver_t <= self.config.duration_sec:
                queue.push(deliver_t, "DELIVER_BOOK", snap)

        def record_fills(t_now: float, fills: list[FillRecord], pre_mid: float | None) -> None:
            if not fills:
                return
            fv_now = fair_value.fair_at(t_now)
            reg_now = fair_value.regime_at(t_now)
            feed_delay = latency.sample_feed_delay()
            deliver_t = t_now + feed_delay

            for f in fills:
                trade_px = book.ticks_to_price(f.price_ticks)
                notional = f.qty_lots * book.lot_size * trade_px
                flow.observe_trade(trade_px)

                # Publish public trade
                if deliver_t <= self.config.duration_sec:
                    queue.push(
                        deliver_t,
                        "DELIVER_TRADE",
                        TradeEvent(
                            timestamp=t_now,
                            sequence_id=f.sequence_id,
                            price_ticks=f.price_ticks,
                            price=trade_px,
                            qty_lots=f.qty_lots,
                            aggressor_side=f.taker_side,
                        ),
                    )

                # Update maker if it is a registered MM agent
                maker_adapter = adapter_map.get(f.maker_id)
                if maker_adapter is not None:
                    maker_side = f.taker_side.opposite
                    acct = maker_adapter.account
                    if maker_side is Side.BUY:
                        acct.cash -= notional + f.maker_fee
                        acct.inventory_lots += f.qty_lots
                    else:
                        acct.cash += notional - f.maker_fee
                        acct.inventory_lots -= f.qty_lots
                    acct.fees_paid += f.maker_fee
                    acct.realized_volume_lots += f.qty_lots
                    acct.maker_volume_lots += f.qty_lots

                    if f.maker_remaining_lots > 0:
                        acct.open_orders[f.maker_order_id] = (
                            maker_side,
                            f.price_ticks,
                            f.maker_remaining_lots,
                        )
                    else:
                        acct.open_orders.pop(f.maker_order_id, None)

                    episode_results[f.maker_id].fills.append(
                        LoggedFill(
                            timestamp=t_now,
                            agent_id=f.maker_id,
                            order_id=f.maker_order_id,
                            client_order_id=f.maker_client_order_id,
                            side=maker_side,
                            price_ticks=f.price_ticks,
                            price=trade_px,
                            qty_lots=f.qty_lots,
                            fee=f.maker_fee,
                            is_maker=True,
                            mid_at_fill=pre_mid,
                            fair_at_fill=fv_now,
                            regime_at_fill=reg_now,
                        )
                    )
                    if deliver_t <= self.config.duration_sec:
                        queue.push(
                            deliver_t,
                            "DELIVER_FILL",
                            (
                                f.maker_id,
                                FillEvent(
                                    timestamp=t_now,
                                    order_id=f.maker_order_id,
                                    client_order_id=f.maker_client_order_id,
                                    side=maker_side,
                                    price_ticks=f.price_ticks,
                                    price=trade_px,
                                    qty_lots=f.qty_lots,
                                    remaining_lots=f.maker_remaining_lots,
                                    fee=f.maker_fee,
                                    is_maker=True,
                                    mid_at_fill=pre_mid,
                                    fair_at_fill=None,
                                ),
                            ),
                        )

                # Update taker if it is a registered MM agent
                taker_adapter = adapter_map.get(f.taker_id)
                if taker_adapter is not None:
                    taker_side = f.taker_side
                    acct = taker_adapter.account
                    if taker_side is Side.BUY:
                        acct.cash -= notional + f.taker_fee
                        acct.inventory_lots += f.qty_lots
                    else:
                        acct.cash += notional - f.taker_fee
                        acct.inventory_lots -= f.qty_lots
                    acct.fees_paid += f.taker_fee
                    acct.realized_volume_lots += f.qty_lots
                    acct.taker_volume_lots += f.qty_lots

                    episode_results[f.taker_id].fills.append(
                        LoggedFill(
                            timestamp=t_now,
                            agent_id=f.taker_id,
                            order_id=f.taker_order_id,
                            client_order_id=f.taker_client_order_id,
                            side=taker_side,
                            price_ticks=f.price_ticks,
                            price=trade_px,
                            qty_lots=f.qty_lots,
                            fee=f.taker_fee,
                            is_maker=False,
                            mid_at_fill=pre_mid,
                            fair_at_fill=fv_now,
                            regime_at_fill=reg_now,
                        )
                    )
                    if deliver_t <= self.config.duration_sec:
                        queue.push(
                            deliver_t,
                            "DELIVER_FILL",
                            (
                                f.taker_id,
                                FillEvent(
                                    timestamp=t_now,
                                    order_id=f.taker_order_id,
                                    client_order_id=f.taker_client_order_id,
                                    side=taker_side,
                                    price_ticks=f.price_ticks,
                                    price=trade_px,
                                    qty_lots=f.qty_lots,
                                    remaining_lots=f.taker_remaining_lots,
                                    fee=f.taker_fee,
                                    is_maker=False,
                                    mid_at_fill=pre_mid,
                                    fair_at_fill=None,
                                ),
                            ),
                        )

        def schedule_agent_actions(t_now: float, agent_id: str, actions: list[AgentAction]) -> None:
            if not actions:
                return
            delay = latency.sample_agent_delay()
            arrive_t = t_now + delay
            if arrive_t <= self.config.duration_sec:
                queue.push(arrive_t, "AGENT_ACTIONS", (agent_id, actions))

        while not queue.empty():
            ev = queue.pop()
            t = ev.timestamp
            if ev.event_type == "END_SIM" or t > self.config.duration_sec:
                break
            total_events += 1

            etype = ev.event_type

            if etype == "ANCHOR_REFRESH":
                if flow.refresh_anchor(t, book, queue):
                    publish_book(t)

            elif etype == "NOISE_ARRIVAL":
                pre_mid = book.mid_price()
                fills = flow.handle_noise(t, book, queue)
                record_fills(t, fills, pre_mid)
                publish_book(t)

            elif etype == "INFORMED_ARRIVAL":
                pre_mid = book.mid_price()
                fills = flow.handle_informed(t, book, queue)
                record_fills(t, fills, pre_mid)
                if fills:
                    publish_book(t)

            elif etype == "MOMENTUM_ARRIVAL":
                pre_mid = book.mid_price()
                fills = flow.handle_momentum(t, book, queue)
                record_fills(t, fills, pre_mid)
                if fills:
                    publish_book(t)

            elif etype == "TOXIC_BURST":
                flow.schedule_toxic_burst(t, queue)

            elif etype == "TOXIC_SWEEP_ORDER":
                side, qty = ev.payload
                pre_mid = book.mid_price()
                fills = flow.execute_toxic_sweep(t, book, side, qty)
                record_fills(t, fills, pre_mid)
                if fills:
                    publish_book(t)

            elif etype == "TOXIC_STUFF_STEP":
                flow.execute_quote_stuffing(t, book, ev.payload)
                publish_book(t)

            elif etype == "DELIVER_BOOK":
                snap: BookSnapshot = ev.payload
                for aid, adapter in adapter_map.items():
                    t0 = time.perf_counter_ns()
                    actions = adapter.handle_book_update(snap)
                    episode_results[aid].decision_latencies_ns.append(time.perf_counter_ns() - t0)
                    schedule_agent_actions(t, aid, actions)

            elif etype == "DELIVER_TRADE":
                trade: TradeEvent = ev.payload
                for aid, adapter in adapter_map.items():
                    t0 = time.perf_counter_ns()
                    actions = adapter.handle_trade(trade)
                    episode_results[aid].decision_latencies_ns.append(time.perf_counter_ns() - t0)
                    schedule_agent_actions(t, aid, actions)

            elif etype == "DELIVER_FILL":
                aid, fill_ev = ev.payload
                adapter = adapter_map[aid]
                t0 = time.perf_counter_ns()
                actions = adapter.handle_fill(fill_ev)
                episode_results[aid].decision_latencies_ns.append(time.perf_counter_ns() - t0)
                schedule_agent_actions(t, aid, actions)

            elif etype == "AGENT_TIMER":
                next_t = t + self.config.timer_interval_sec
                if next_t <= self.config.duration_sec:
                    queue.push(next_t, "AGENT_TIMER", None)
                for aid, adapter in adapter_map.items():
                    t0 = time.perf_counter_ns()
                    actions = adapter.handle_timer(t)
                    episode_results[aid].decision_latencies_ns.append(time.perf_counter_ns() - t0)
                    schedule_agent_actions(t, aid, actions)

            elif etype == "AGENT_ACTIONS":
                aid, actions = ev.payload
                adapter = adapter_map[aid]
                acct = adapter.account
                book_changed = False

                for act in actions:
                    if isinstance(act, CancelAllIntent):
                        cancelled = book.cancel_all(aid)
                        for ord_obj in cancelled:
                            acct.open_orders.pop(ord_obj.order_id, None)
                        if cancelled:
                            book_changed = True

                    elif isinstance(act, CancelIntent):
                        oid = act.order_id
                        if oid is None and act.client_order_id is not None:
                            oid = acct.client_to_exchange_id.get(act.client_order_id)
                        if oid is not None:
                            cancelled_ord = book.cancel_order(aid, oid)
                            if cancelled_ord is not None:
                                acct.open_orders.pop(oid, None)
                                book_changed = True

                    elif isinstance(act, OrderIntent):
                        acct.pending_orders.pop(act.client_order_id, None)
                        pre_mid = book.mid_price()
                        res = book.submit_order(
                            trader_id=aid,
                            client_order_id=act.client_order_id,
                            side=act.side,
                            order_type=act.order_type,
                            qty_lots=act.qty_lots,
                            timestamp=t,
                            price_ticks=act.price_ticks,
                            time_in_force=act.time_in_force,
                            post_only=act.post_only,
                        )
                        if res.accepted:
                            acct.client_to_exchange_id[act.client_order_id] = res.order_id
                            if res.resting_lots > 0 and act.price_ticks is not None:
                                acct.open_orders[res.order_id] = (
                                    act.side,
                                    act.price_ticks,
                                    res.resting_lots,
                                )
                            if res.fills:
                                record_fills(t, list(res.fills), pre_mid)
                            if res.resting_lots > 0 or res.fills:
                                book_changed = True
                        ack = OrderAck(
                            timestamp=t,
                            client_order_id=act.client_order_id,
                            order_id=res.order_id if res.accepted else None,
                            accepted=res.accepted,
                            reason=res.reason,
                            side=act.side,
                            price_ticks=act.price_ticks,
                            qty_lots=act.qty_lots,
                        )
                        adapter.handle_order_ack(ack)

                if book_changed:
                    publish_book(t)

            elif etype == "SAMPLE_MARK":
                mark = current_mark(t)
                fv_now = fair_value.fair_at(t)
                reg_now = fair_value.regime_at(t)
                mid_series.append((t, mark))
                fair_series.append((t, fv_now))
                for aid, adapter in adapter_map.items():
                    eq = adapter.account.mark_to_market(mark, lot_size=self.config.lot_size)
                    episode_results[aid].equity_curve.append(
                        EquityPoint(
                            timestamp=t,
                            mid_price=mark,
                            fair_price=fv_now,
                            equity=eq,
                            cash=adapter.account.cash,
                            inventory_lots=adapter.account.inventory_lots,
                            regime=reg_now,
                        )
                    )
                next_sample = t + self.config.timer_interval_sec
                if next_sample <= self.config.duration_sec:
                    queue.push(next_sample, "SAMPLE_MARK", None)

        final_mark = current_mark(self.config.duration_sec)
        for aid, adapter in adapter_map.items():
            res = episode_results[aid]
            res.final_mark_price = final_mark
            res.final_equity = adapter.account.mark_to_market(final_mark, lot_size=self.config.lot_size)
            res.risk_violations = list(adapter.risk_manager.violations)
            res.kill_switch_triggered = adapter.risk_manager.kill_switch_active
            res.kill_switch_time = adapter.risk_manager.kill_switch_time

        wall_elapsed = max(1e-9, time.perf_counter() - wall_start)
        return SimulationResult(
            seed=seed,
            duration_sec=self.config.duration_sec,
            tick_size=self.config.tick_size,
            lot_size=self.config.lot_size,
            dominant_regime=fair_value.dominant_regime(self.config.duration_sec),
            regime_counts=fair_value.regime_counts(self.config.duration_sec),
            mid_series=mid_series,
            fair_series=fair_series,
            agent_results=episode_results,
            total_events=total_events,
            wall_time_sec=wall_elapsed,
        )
