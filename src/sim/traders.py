"""Background trader population and toxic-flow generators."""

from __future__ import annotations

import math

import numpy as np

from src.interface.types import OrderType, Side, TimeInForce
from src.sim.config import SimConfig
from src.sim.fair_value import FairValueProcess
from src.sim.latency import EventQueue
from src.sim.order_book import LimitOrderBook


class BackgroundFlowManager:
    """Generates anchor liquidity, noise, informed, momentum, and toxic flow."""

    ANCHOR_ID = "__anchor__"
    NOISE_ID = "__noise__"
    INFORMED_ID = "__informed__"
    MOMENTUM_ID = "__momentum__"
    TOXIC_ID = "__toxic__"

    def __init__(
        self,
        config: SimConfig,
        fair_value: FairValueProcess,
        rng: np.random.Generator,
    ) -> None:
        self.config = config
        self.fair_value = fair_value
        self.rng = rng
        self._msg_seq = 0
        self._trade_ema: float | None = None
        self._prev_ema: float | None = None

    def _next_cid(self, prefix: str) -> str:
        self._msg_seq += 1
        return f"{prefix}_{self._msg_seq}"

    def schedule_initial_events(self, queue: EventQueue) -> None:
        """Seed initial anchor, flow, and toxic-burst timers."""
        if self.config.enable_anchor_liquidity:
            queue.push(0.0, "ANCHOR_REFRESH", None)
        queue.push(self._sample_exp(self.config.fair_value.calm.noise_rate_per_sec), "NOISE_ARRIVAL", None)
        if self.config.fair_value.calm.informed_rate_per_sec * self.config.informed_rate_multiplier > 0:
            queue.push(0.08, "INFORMED_ARRIVAL", None)
        if self.config.fair_value.calm.momentum_rate_per_sec > 0:
            queue.push(0.15, "MOMENTUM_ARRIVAL", None)
        if self.config.fair_value.calm.toxic_burst_rate_per_sec * self.config.toxic_multiplier > 0:
            queue.push(1.5, "TOXIC_BURST", None)

    def observe_trade(self, price: float) -> None:
        """Update short-term trade-price EMA for momentum traders."""
        if self._trade_ema is None:
            self._trade_ema = price
            self._prev_ema = price
        else:
            self._prev_ema = self._trade_ema
            self._trade_ema = 0.25 * price + 0.75 * self._trade_ema

    def refresh_anchor(self, t: float, book: LimitOrderBook, queue: EventQueue) -> bool:
        """Refresh background passive depth around latent fair value ``V(t)``."""
        if not self.config.enable_anchor_liquidity:
            return False

        book.cancel_all(self.ANCHOR_ID)
        fv = self.fair_value.fair_at(t)
        fv_ticks = book.price_to_ticks(fv)
        half = self.config.traders.anchor_half_spread_ticks
        levels = self.config.traders.anchor_levels
        qty = self.config.traders.anchor_qty_lots

        for lvl in range(levels):
            bid_ticks = max(1, fv_ticks - half - lvl)
            ask_ticks = max(bid_ticks + 1, fv_ticks + half + lvl)
            book.submit_order(
                trader_id=self.ANCHOR_ID,
                client_order_id=self._next_cid("anc_b"),
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                qty_lots=qty,
                timestamp=t,
                price_ticks=bid_ticks,
                time_in_force=TimeInForce.GTC,
                post_only=True,
            )
            book.submit_order(
                trader_id=self.ANCHOR_ID,
                client_order_id=self._next_cid("anc_s"),
                side=Side.SELL,
                order_type=OrderType.LIMIT,
                qty_lots=qty,
                timestamp=t,
                price_ticks=ask_ticks,
                time_in_force=TimeInForce.GTC,
                post_only=True,
            )

        next_t = t + self.config.traders.anchor_refresh_sec
        if next_t <= self.config.duration_sec:
            queue.push(next_t, "ANCHOR_REFRESH", None)
        return True

    def handle_noise(self, t: float, book: LimitOrderBook, queue: EventQueue) -> list:
        """Generate a Poisson noise order (market or near-touch passive limit)."""
        regime = self.fair_value.regime_at(t)
        rp = self.config.fair_value.params_for(regime)

        next_t = t + self._sample_exp(rp.noise_rate_per_sec)
        if next_t <= self.config.duration_sec:
            queue.push(next_t, "NOISE_ARRIVAL", None)

        # Keep noise book clean by cancelling oldest noise order occasionally
        noise_ids = book.trader_order_ids(self.NOISE_ID)
        if len(noise_ids) > 12:
            book.cancel_order(self.NOISE_ID, noise_ids[0])

        side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL
        qty = int(self.rng.integers(1, self.config.traders.noise_max_qty_lots + 1))

        if float(self.rng.random()) < self.config.traders.noise_market_prob:
            res = book.submit_order(
                trader_id=self.NOISE_ID,
                client_order_id=self._next_cid("noi_m"),
                side=side,
                order_type=OrderType.MARKET,
                qty_lots=qty,
                timestamp=t,
            )
            return list(res.fills)

        fv_ticks = book.price_to_ticks(self.fair_value.fair_at(t))
        bb = book.best_bid_ticks()
        ba = book.best_ask_ticks()
        offset = int(self.rng.integers(1, 5))
        if side is Side.BUY:
            ref = bb if bb is not None else fv_ticks - 1
            px = max(1, min(fv_ticks - 1, ref) - (offset - 1))
            if ba is not None and px >= ba:
                px = max(1, ba - 1)
        else:
            ref = ba if ba is not None else fv_ticks + 1
            px = max(fv_ticks + 1, ref) + (offset - 1)
            if bb is not None and px <= bb:
                px = bb + 1

        res = book.submit_order(
            trader_id=self.NOISE_ID,
            client_order_id=self._next_cid("noi_l"),
            side=side,
            order_type=OrderType.LIMIT,
            qty_lots=qty,
            timestamp=t,
            price_ticks=px,
            time_in_force=TimeInForce.GTC,
        )
        return list(res.fills)

    def handle_informed(self, t: float, book: LimitOrderBook, queue: EventQueue) -> list:
        """Informed trader peeks at ``V(t + horizon)`` and picks off mispriced quotes."""
        regime = self.fair_value.regime_at(t)
        rp = self.config.fair_value.params_for(regime)
        rate = rp.informed_rate_per_sec * self.config.informed_rate_multiplier
        if rate > 0.0:
            next_t = t + self._sample_exp(rate)
            if next_t <= self.config.duration_sec:
                queue.push(next_t, "INFORMED_ARRIVAL", None)

        future_fv = self.fair_value.fair_at(t + self.config.traders.informed_horizon_sec)
        future_ticks = book.price_to_ticks(future_fv)
        edge = self.config.traders.informed_edge_ticks

        bb = book.best_bid_ticks()
        ba = book.best_ask_ticks()
        qty = self.config.traders.informed_qty_lots

        if ba is not None and future_ticks >= ba + edge:
            # Future fair value is strictly above ask: sweep up to future_ticks
            res = book.submit_order(
                trader_id=self.INFORMED_ID,
                client_order_id=self._next_cid("inf_b"),
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                qty_lots=qty,
                timestamp=t,
                price_ticks=max(ba, future_ticks),
                time_in_force=TimeInForce.IOC,
            )
            return list(res.fills)

        if bb is not None and future_ticks <= bb - edge:
            res = book.submit_order(
                trader_id=self.INFORMED_ID,
                client_order_id=self._next_cid("inf_s"),
                side=Side.SELL,
                order_type=OrderType.LIMIT,
                qty_lots=qty,
                timestamp=t,
                price_ticks=max(1, min(bb, future_ticks)),
                time_in_force=TimeInForce.IOC,
            )
            return list(res.fills)

        return []

    def handle_momentum(self, t: float, book: LimitOrderBook, queue: EventQueue) -> list:
        """Momentum trader follows recent trade-price drift."""
        regime = self.fair_value.regime_at(t)
        rp = self.config.fair_value.params_for(regime)
        if rp.momentum_rate_per_sec > 0.0:
            next_t = t + self._sample_exp(rp.momentum_rate_per_sec)
            if next_t <= self.config.duration_sec:
                queue.push(next_t, "MOMENTUM_ARRIVAL", None)

        if self._trade_ema is None or self._prev_ema is None:
            return []
        diff = self._trade_ema - self._prev_ema
        if abs(diff) < 0.5 * book.tick_size:
            return []

        side = Side.BUY if diff > 0 else Side.SELL
        qty = int(self.rng.integers(1, 4))
        res = book.submit_order(
            trader_id=self.MOMENTUM_ID,
            client_order_id=self._next_cid("mom"),
            side=side,
            order_type=OrderType.MARKET,
            qty_lots=qty,
            timestamp=t,
        )
        return list(res.fills)

    def schedule_toxic_burst(self, t: float, queue: EventQueue) -> None:
        """Trigger a toxic-flow burst (sweep, quote-stuffing, or one-sided run)."""
        regime = self.fair_value.regime_at(t)
        rp = self.config.fair_value.params_for(regime)
        rate = rp.toxic_burst_rate_per_sec * self.config.toxic_multiplier
        if rate > 0.0:
            next_t = t + self._sample_exp(rate)
            if next_t <= self.config.duration_sec:
                queue.push(next_t, "TOXIC_BURST", None)

        burst_kind = int(self.rng.choice(3, p=[0.40, 0.25, 0.35]))
        side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL

        if burst_kind == 0:
            # Aggressive sweep burst
            for i in range(self.config.traders.toxic_sweep_orders):
                queue.push(
                    t + i * 0.008,
                    "TOXIC_SWEEP_ORDER",
                    (side, self.config.traders.toxic_sweep_qty_lots),
                )
        elif burst_kind == 1:
            # Quote-stuffing-like place+cancel burst off-touch
            for i in range(self.config.traders.stuffing_burst_msgs):
                queue.push(t + i * 0.002, "TOXIC_STUFF_STEP", side)
        else:
            # One-sided toxic run
            n_run = 8
            for i in range(n_run):
                queue.push(t + i * 0.12, "TOXIC_SWEEP_ORDER", (side, 3))

    def execute_toxic_sweep(self, t: float, book: LimitOrderBook, side: Side, qty_lots: int) -> list:
        """Execute one leg of an aggressive sweep or one-sided run."""
        res = book.submit_order(
            trader_id=self.TOXIC_ID,
            client_order_id=self._next_cid("tox_sw"),
            side=side,
            order_type=OrderType.MARKET,
            qty_lots=qty_lots,
            timestamp=t,
        )
        return list(res.fills)

    def execute_quote_stuffing(self, t: float, book: LimitOrderBook, side: Side) -> None:
        """Place and immediately cancel an off-touch order to generate book churn."""
        fv_ticks = book.price_to_ticks(self.fair_value.fair_at(t))
        px = max(1, fv_ticks - 5) if side is Side.BUY else fv_ticks + 5
        res = book.submit_order(
            trader_id=self.TOXIC_ID,
            client_order_id=self._next_cid("tox_stf"),
            side=side,
            order_type=OrderType.LIMIT,
            qty_lots=1,
            timestamp=t,
            price_ticks=px,
            time_in_force=TimeInForce.GTC,
            post_only=True,
        )
        if res.accepted and res.resting_lots > 0:
            book.cancel_order(self.TOXIC_ID, res.order_id)

    def _sample_exp(self, rate: float) -> float:
        safe_rate = max(1e-6, rate)
        return float(self.rng.exponential(1.0 / safe_rate))
