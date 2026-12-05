"""Adaptive Avellaneda-Stoikov market-making agent with toxicity & regime defense."""

from __future__ import annotations

import math
from typing import Any

from src.agent.baselines import _QuoteManagerMixin
from src.agent.config import AgentConfig
from src.agent.estimators import (
    OnlineVolatilityEstimator,
    OrderArrivalIntensityEstimator,
    RegimeDetector,
    ToxicityMonitor,
)
from src.interface.agent import MarketMakerAgent
from src.interface.types import (
    AgentAction,
    BookSnapshot,
    FillEvent,
    OrderAck,
    Regime,
    TradeEvent,
)


class AdaptiveASAgent(_QuoteManagerMixin, MarketMakerAgent):
    """Flagship Avellaneda-Stoikov agent with online toxicity, regime, and anti-gaming logic."""

    def __init__(self, agent_id: str = "adaptive_as", config: AgentConfig | None = None) -> None:
        super().__init__(agent_id)
        self.config = config or AgentConfig()
        self.vol_est = OnlineVolatilityEstimator(self.config)
        self.kappa_est = OrderArrivalIntensityEstimator(self.config)
        self.regime_det = RegimeDetector(self.config)
        self.tox_mon = ToxicityMonitor(self.config)

        self._init_quote_state()
        self._duration_sec: float = 120.0
        self._tick_size: float = 0.01
        self._lot_size: float = 1.0
        self._maker_fee_bps: float = 0.0
        self._taker_fee_bps: float = 0.0
        self._agent_latency_sec: float = 0.0
        self._feed_latency_sec: float = 0.0
        self._cooldown_until: float = -1.0
        self._last_book_time: float | None = None
        self._current_regime: Regime = Regime.CALM

    def reset(self, seed: int, context: dict[str, Any] | None = None) -> None:
        """Reset all strategy, estimator, and quote states."""
        self._init_quote_state()
        self.vol_est.reset()
        self.kappa_est.reset()
        self.regime_det.reset()
        self.tox_mon.reset()
        self._cooldown_until = -1.0
        self._last_book_time = None
        self._current_regime = Regime.CALM

        if context:
            if "duration_sec" in context:
                self._duration_sec = float(context["duration_sec"])
            if "tick_size" in context:
                self._tick_size = float(context["tick_size"])
            if "lot_size" in context:
                self._lot_size = float(context["lot_size"])
            if "maker_fee_bps" in context:
                self._maker_fee_bps = float(context["maker_fee_bps"])
            if "taker_fee_bps" in context:
                self._taker_fee_bps = float(context["taker_fee_bps"])
            if "agent_latency_sec" in context:
                self._agent_latency_sec = float(context["agent_latency_sec"])
            if "feed_latency_sec" in context:
                self._feed_latency_sec = float(context["feed_latency_sec"])
            if "max_abs_inventory_lots" in context:
                self.config = self.config.model_copy(
                    update={"max_abs_inventory_lots": int(context["max_abs_inventory_lots"])}
                )

    def on_order_ack(self, ack: OrderAck) -> None:
        self._handle_ack_base(ack)

    def on_fill(self, fill: FillEvent) -> list[AgentAction]:
        if fill is None or not math.isfinite(fill.price) or fill.price <= 0 or fill.qty_lots <= 0:
            return []
        self._handle_fill_base(fill)
        tick_size = self._last_snapshot.tick_size if self._last_snapshot is not None else self._tick_size
        self.kappa_est.on_fill(fill, tick_size)
        self.tox_mon.on_fill(fill)
        if self._last_snapshot is not None:
            return self._compute_quotes(self._last_snapshot, fill.timestamp, force=True)
        return []

    def on_trade(self, trade: TradeEvent) -> list[AgentAction]:
        if trade is None or not math.isfinite(trade.price) or trade.price <= 0 or trade.qty_lots <= 0:
            return []
        self.tox_mon.on_trade(trade)
        # React immediately if trade pushed toxicity above pull threshold
        if self.config.enable_toxicity and self._last_snapshot is not None:
            tox, _ = self.tox_mon.composite_toxicity()
            if tox >= self.config.tox_pull_threshold:
                return self._pull_all("toxicity_pull_on_trade")
        return []

    def on_timer(self, timestamp: float) -> list[AgentAction]:
        if not math.isfinite(timestamp):
            return self._pull_all("malformed_timestamp")
        if self._last_snapshot is None:
            return []
        # Stale / frozen feed protection
        if (
            self.config.enable_anti_gaming
            and self._last_book_time is not None
            and (timestamp - self._last_book_time) > self.config.stale_feed_timeout_sec
        ):
            return self._pull_all("stale_feed")
        return self._compute_quotes(self._last_snapshot, timestamp, force=False)

    def on_book_update(self, snapshot: BookSnapshot) -> list[AgentAction]:
        if (
            snapshot is None
            or not math.isfinite(snapshot.timestamp)
            or not math.isfinite(snapshot.tick_size)
            or snapshot.tick_size <= 0.0
            or not math.isfinite(snapshot.lot_size)
            or snapshot.lot_size <= 0.0
        ):
            return self._pull_all("malformed_snapshot")

        if (
            not snapshot.is_two_sided
            or snapshot.mid_price is None
            or not math.isfinite(snapshot.mid_price)
            or snapshot.mid_price <= 0.0
            or (
                snapshot.best_bid_ticks is not None
                and snapshot.best_ask_ticks is not None
                and snapshot.best_bid_ticks >= snapshot.best_ask_ticks
            )
        ):
            return self._pull_all("one_sided_empty_or_crossed_book")

        self._last_snapshot = snapshot
        self._last_book_time = snapshot.timestamp
        self.tox_mon.on_book_update(snapshot)

        _, jump = self.vol_est.update(snapshot.timestamp, snapshot.mid_price)
        if jump and self.config.enable_anti_gaming:
            self._cooldown_until = snapshot.timestamp + self.config.jump_cooldown_sec
            return self._pull_all("post_jump_cooldown")

        if self.config.enable_regime:
            self._current_regime = self.regime_det.update(snapshot.timestamp, self.vol_est)

        return self._compute_quotes(snapshot, snapshot.timestamp, force=False)

    def _compute_quotes(
        self,
        snap: BookSnapshot,
        timestamp: float,
        force: bool,
    ) -> list[AgentAction]:
        if not snap.is_two_sided or snap.mid_price is None:
            return self._pull_all("missing_two_sided")

        if self.config.enable_anti_gaming and timestamp < self._cooldown_until:
            return self._pull_all("jump_cooldown_active")

        tox, dir_tox = (0.0, 0.0)
        pull_bid = False
        pull_ask = False
        if self.config.enable_toxicity:
            tox, dir_tox = self.tox_mon.composite_toxicity()
            if tox >= self.config.tox_pull_threshold:
                if abs(dir_tox) < 0.25 or tox >= 0.93:
                    return self._pull_all("extreme_toxicity_pull")
                if dir_tox > 0:
                    pull_ask = True
                else:
                    pull_bid = True

        mid = snap.mid_price
        tick = snap.tick_size

        # Regime-dependent gamma and spread floor
        gamma = self.config.gamma_base
        spread_floor = self.config.spread_floor_calm_ticks
        if self.config.enable_regime:
            if self._current_regime is Regime.VOLATILE:
                gamma *= self.config.gamma_volatile_mult
                spread_floor = self.config.spread_floor_volatile_ticks
            elif self._current_regime is Regime.CRISIS:
                gamma *= self.config.gamma_crisis_mult
                spread_floor = self.config.spread_floor_crisis_ticks

        tau = (
            max(1.0, self._duration_sec - timestamp)
            if self.config.use_remaining_horizon
            else self.config.effective_tau_sec
        )
        sigma_d = mid * self.vol_est.sigma_eff
        var_tau = (sigma_d * sigma_d) * tau

        # Avellaneda-Stoikov reservation price & optimal spread
        q = self._inventory_lots
        max_inv = self.config.max_abs_inventory_lots
        raw_skew = q * gamma * var_tau
        # Cap skew unless inventory is near hard limit so quotes never cross mid adversely
        max_skew = max(2.0 * tick, 0.8 * half_spread_prelim) if False else None  # computed after delta_as
        delta_as = gamma * var_tau + (2.0 / gamma) * math.log(1.0 + gamma / self.kappa_est.kappa)
        half_spread_ticks = 0.5 * delta_as / tick

        # Toxicity (deadzone above 0.22 so normal calm noise stays competitive),
        # jump-decay, and adverse-selection feedback widening
        tox_excess = max(0.0, (tox - 0.22) / 0.78)
        if self.config.enable_toxicity and tox_excess > 0.0:
            half_spread_ticks *= 1.0 + self.config.tox_spread_mult * tox_excess
        if self.config.enable_as_feedback:
            half_spread_ticks += self.config.as_feedback_gain * self.tox_mon.adverse_selection_ticks
        if self.config.enable_anti_gaming and self.vol_est.jump_intensity > 0.05:
            half_spread_ticks += 1.2 * self.vol_est.jump_intensity

        half_spread_ticks = max(
            float(self.config.min_half_spread_ticks),
            float(spread_floor),
            min(float(self.config.max_half_spread_ticks), half_spread_ticks),
        )

        # Bound inventory skew relative to half-spread unless critically near inventory limit
        skew_cap_d = (half_spread_ticks * tick) if abs(q) < int(0.75 * max_inv) else ((half_spread_ticks + 1.5) * tick)
        bounded_skew = max(-skew_cap_d, min(skew_cap_d, raw_skew))
        res_price = mid - bounded_skew

        # Asymmetric protection against directional toxic flow
        bid_extra = 0.0
        ask_extra = 0.0
        if self.config.enable_toxicity:
            if dir_tox > 0.18:
                ask_extra = self.config.tox_skew_ticks * dir_tox
            elif dir_tox < -0.18:
                bid_extra = self.config.tox_skew_ticks * (-dir_tox)

        res_ticks = res_price / tick
        bid_ticks = max(1, int(round(res_ticks - (half_spread_ticks + bid_extra))))
        ask_ticks = max(bid_ticks + 2, int(round(res_ticks + (half_spread_ticks + ask_extra))))

        # Keep passive relative to current BBO when post-only
        if snap.best_ask_ticks is not None and bid_ticks >= snap.best_ask_ticks:
            bid_ticks = max(1, snap.best_ask_ticks - 1)
        if snap.best_bid_ticks is not None and ask_ticks <= snap.best_bid_ticks:
            ask_ticks = snap.best_bid_ticks + 1
        if bid_ticks >= ask_ticks:
            ask_ticks = bid_ticks + 2

        # Inventory & toxicity size scaling
        inv_frac = min(1.0, abs(q) / max(1, max_inv))
        scale = max(0.1, (1.0 - self.config.inventory_size_decay * inv_frac) * (1.0 - self.config.tox_size_decay * tox))
        base_qty = max(
            self.config.min_order_size_lots,
            int(round(self.config.base_order_size_lots * scale)),
        )

        # Reduce quote size on the inventory-increasing side; pull exposed side if toxic
        bid_qty = (
            0
            if (pull_bid or q >= max_inv)
            else (self.config.min_order_size_lots if q > int(0.7 * max_inv) else base_qty)
        )
        ask_qty = (
            0
            if (pull_ask or q <= -max_inv)
            else (self.config.min_order_size_lots if q < -int(0.7 * max_inv) else base_qty)
        )

        return self._sync_quotes_preserve_queue(
            bid_ticks,
            bid_qty,
            ask_ticks,
            ask_qty,
            reprice_threshold_ticks=self.config.reprice_threshold_ticks,
            timestamp=timestamp,
        )

    def _sync_quotes_preserve_queue(
        self,
        target_bid_ticks: int | None,
        bid_qty: int,
        target_ask_ticks: int | None,
        ask_qty: int,
        reprice_threshold_ticks: int,
        timestamp: float,
    ) -> list[AgentAction]:
        """Avoid cancelling resting quotes for tiny size changes when price is within threshold."""
        actions: list[AgentAction] = self._flush_orphan_cancels(timestamp)
        for side, current, t_px, t_qty in (
            ("BUY", self._active_bid, target_bid_ticks, bid_qty),
            ("SELL", self._active_ask, target_ask_ticks, ask_qty),
        ):
            if current is not None and t_px is not None and t_qty > 0:
                px_diff = abs(current.price_ticks - t_px)
                qty_diff = abs(current.qty_lots - t_qty)
                # Preserve FIFO queue priority if price didn't move enough and size delta is small
                if px_diff < max(1, reprice_threshold_ticks) and qty_diff <= 1:
                    continue
            from src.interface.types import Side

            s_enum = Side.BUY if side == "BUY" else Side.SELL
            actions.extend(
                self._sync_side(
                    side=s_enum,
                    current=current,
                    target_px=t_px,
                    target_qty=t_qty,
                    reprice_threshold_ticks=reprice_threshold_ticks,
                    timestamp=timestamp,
                )
            )
        return actions
