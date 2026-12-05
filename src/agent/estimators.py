"""Online microstructure estimators: volatility, arrival intensity, regime, and toxicity."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from src.agent.config import AgentConfig
from src.interface.types import BookSnapshot, FillEvent, Regime, TradeEvent


class OnlineVolatilityEstimator:
    """Dual-timescale EWMA volatility estimator with macro sampling and jump detection."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.sigma_fast: float = config.vol_default_per_sqrt_sec
        self.sigma_slow: float = config.vol_default_per_sqrt_sec
        self.last_mid: float | None = None
        self.last_time: float | None = None
        self._prev_instant_mid: float | None = None
        self._prev_instant_time: float | None = None
        self.jump_detected: bool = False
        self.jump_intensity: float = 0.0

    def reset(self) -> None:
        """Reset estimator state."""
        self.sigma_fast = self.config.vol_default_per_sqrt_sec
        self.sigma_slow = self.config.vol_default_per_sqrt_sec
        self.last_mid = None
        self.last_time = None
        self._prev_instant_mid = None
        self._prev_instant_time = None
        self.jump_detected = False
        self.jump_intensity = 0.0

    def update(self, timestamp: float, mid_price: float) -> tuple[float, bool]:
        """Check every tick for extreme jumps; update EWMA diffusion vol on macro grid."""
        self.jump_detected = False
        if mid_price <= 0.0:
            return self.sigma_eff, False

        # Instantaneous jump guard (immune to tiny dt division via minimum effective dt=0.05s)
        if self._prev_instant_mid is not None and self._prev_instant_time is not None:
            dt_inst = max(0.05, timestamp - self._prev_instant_time)
            inst_ret = abs(math.log(mid_price / self._prev_instant_mid))
            expected_inst = max(2e-4, self.sigma_slow * math.sqrt(dt_inst))
            # Require both statistical z-score AND meaningful absolute move (> 6 bps)
            if inst_ret > 6e-4 and (inst_ret / expected_inst) >= self.config.jump_sigma_threshold:
                self.jump_detected = True
                self.jump_intensity = min(3.0, self.jump_intensity + 1.0)

        self._prev_instant_mid = mid_price
        self._prev_instant_time = timestamp

        if self.last_mid is None or self.last_time is None:
            self.last_mid = mid_price
            self.last_time = timestamp
            return self.sigma_eff, self.jump_detected

        dt = timestamp - self.last_time
        if dt < self.config.vol_sample_interval_sec:
            return self.sigma_eff, self.jump_detected

        log_ret = math.log(mid_price / self.last_mid)
        sqrt_dt = math.sqrt(dt)
        inst_vol = abs(log_ret) / sqrt_dt

        self.jump_intensity *= math.exp(-dt / 5.0)
        cap = self.config.vol_winsor_mult * self.sigma_slow
        winsor_vol = min(inst_vol, cap)

        af = self.config.vol_fast_alpha
        as_ = self.config.vol_slow_alpha
        self.sigma_fast = (1.0 - af) * self.sigma_fast + af * min(0.02, inst_vol)
        self.sigma_slow = (1.0 - as_) * self.sigma_slow + as_ * min(0.01, winsor_vol)
        self.sigma_fast = max(5e-5, self.sigma_fast)
        self.sigma_slow = max(5e-5, self.sigma_slow)

        self.last_mid = mid_price
        self.last_time = timestamp
        return self.sigma_eff, self.jump_detected

    @property
    def sigma_eff(self) -> float:
        """Conservative effective volatility taking max of fast and slow EWMA."""
        return max(self.sigma_fast, self.sigma_slow)

    @property
    def vol_ratio(self) -> float:
        """Ratio of fast volatility to baseline default volatility."""
        return self.sigma_eff / max(1e-6, self.config.vol_default_per_sqrt_sec)


class OrderArrivalIntensityEstimator:
    """Online estimator for Avellaneda-Stoikov fill intensity decay parameter ``kappa``."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.kappa: float = config.kappa_default
        self._avg_depth_dollar: float = 1.0 / config.kappa_default

    def reset(self) -> None:
        """Reset intensity estimate."""
        self.kappa = self.config.kappa_default
        self._avg_depth_dollar = 1.0 / self.config.kappa_default

    def on_fill(self, fill: FillEvent, tick_size: float) -> float:
        """Update ``kappa`` from realized fill distance relative to pre-fill mid."""
        if not fill.is_maker or fill.mid_at_fill is None:
            return self.kappa
        depth_d = max(0.5 * tick_size, abs(fill.price - fill.mid_at_fill))
        alpha = self.config.kappa_ewma_alpha
        self._avg_depth_dollar = (1.0 - alpha) * self._avg_depth_dollar + alpha * depth_d
        raw_kappa = 1.0 / max(1e-4, self._avg_depth_dollar)
        self.kappa = max(self.config.kappa_min, min(self.config.kappa_max, raw_kappa))
        return self.kappa


class RegimeDetector:
    """Hysteresis-stabilized 3-state volatility/jump regime detector."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.regime: Regime = Regime.CALM
        self._last_switch_time: float = 0.0

    def reset(self) -> None:
        """Reset detected regime to CALM."""
        self.regime = Regime.CALM
        self._last_switch_time = 0.0

    def update(self, timestamp: float, vol_est: OnlineVolatilityEstimator) -> Regime:
        """Classify current regime from volatility ratio and recent jump intensity."""
        score = vol_est.vol_ratio + 0.5 * vol_est.jump_intensity

        if timestamp - self._last_switch_time < 0.75:
            return self.regime

        target = self.regime
        if self.regime is Regime.CALM:
            if score >= self.config.regime_crisis_ratio:
                target = Regime.CRISIS
            elif score >= self.config.regime_volatile_ratio:
                target = Regime.VOLATILE
        elif self.regime is Regime.VOLATILE:
            if score >= self.config.regime_crisis_ratio:
                target = Regime.CRISIS
            elif score <= self.config.regime_volatile_ratio * 0.82:
                target = Regime.CALM
        else:
            if score <= self.config.regime_crisis_ratio * 0.80:
                target = Regime.VOLATILE

        if target is not self.regime:
            self.regime = target
            self._last_switch_time = timestamp
        return self.regime


@dataclass(slots=True)
class _PendingMarkout:
    mature_time: float
    side_sign: int
    fill_price: float
    qty_lots: int


class ToxicityMonitor:
    """Combines OFI, VPIN volume-buckets, trade-sign autocorrelation, and post-fill markout."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.ofi_ewma: float = 0.0
        self._prev_bid_px: int | None = None
        self._prev_bid_qty: int = 0
        self._prev_ask_px: int | None = None
        self._prev_ask_qty: int = 0

        # VPIN state
        self._bucket_buy: int = 0
        self._bucket_sell: int = 0
        self._bucket_total: int = 0
        self._vpin_abs_buckets: deque[float] = deque(maxlen=config.vpin_window_buckets)
        self._vpin_signed_buckets: deque[float] = deque(maxlen=config.vpin_window_buckets)
        self.vpin: float = 0.0
        self.vpin_signed: float = 0.0

        # Trade-sign autocorrelation state
        self._trade_signs: deque[int] = deque(maxlen=config.autocorr_window_trades)
        self.sign_autocorr: float = 0.0

        # Realized markout feedback queue
        self._pending_markouts: deque[_PendingMarkout] = deque()
        self.ewma_markout_ticks: float = 0.0
        self.adverse_selection_ticks: float = 0.0
        self._last_markout_decay_t: float | None = None

    def reset(self) -> None:
        """Reset all toxicity and markout buffers."""
        self.ofi_ewma = 0.0
        self._prev_bid_px = None
        self._prev_bid_qty = 0
        self._prev_ask_px = None
        self._prev_ask_qty = 0
        self._bucket_buy = 0
        self._bucket_sell = 0
        self._bucket_total = 0
        self._vpin_abs_buckets.clear()
        self._vpin_signed_buckets.clear()
        self.vpin = 0.0
        self.vpin_signed = 0.0
        self._trade_signs.clear()
        self.sign_autocorr = 0.0
        self._pending_markouts.clear()
        self.ewma_markout_ticks = 0.0
        self.adverse_selection_ticks = 0.0
        self._last_markout_decay_t = None

    def on_book_update(self, snapshot: BookSnapshot) -> None:
        """Update normalized Order Flow Imbalance (OFI) and evaluate matured markouts."""
        if snapshot.mid_price is not None:
            self._evaluate_markouts(snapshot.timestamp, snapshot.mid_price, snapshot.tick_size)

        if not snapshot.bid_levels or not snapshot.ask_levels:
            return

        bid_px = snapshot.bid_levels[0].price_ticks
        bid_qty = snapshot.bid_levels[0].qty_lots
        ask_px = snapshot.ask_levels[0].price_ticks
        ask_qty = snapshot.ask_levels[0].qty_lots

        if self._prev_bid_px is not None and self._prev_ask_px is not None:
            e_bid = 0
            if bid_px > self._prev_bid_px:
                e_bid = bid_qty
            elif bid_px == self._prev_bid_px:
                e_bid = bid_qty - self._prev_bid_qty
            else:
                e_bid = -self._prev_bid_qty

            e_ask = 0
            if ask_px < self._prev_ask_px:
                e_ask = -ask_qty
            elif ask_px == self._prev_ask_px:
                e_ask = -(ask_qty - self._prev_ask_qty)
            else:
                e_ask = self._prev_ask_qty

            raw_ofi = float(e_bid + e_ask)
            depth_norm = max(1.0, 0.5 * (bid_qty + ask_qty + self._prev_bid_qty + self._prev_ask_qty))
            norm_ofi = max(-1.0, min(1.0, raw_ofi / depth_norm))
            a = self.config.ofi_ewma_alpha
            self.ofi_ewma = (1.0 - a) * self.ofi_ewma + a * norm_ofi

        self._prev_bid_px = bid_px
        self._prev_bid_qty = bid_qty
        self._prev_ask_px = ask_px
        self._prev_ask_qty = ask_qty

    def on_trade(self, trade: TradeEvent) -> None:
        """Update VPIN volume buckets and trade-sign lag-1 autocorrelation."""
        sign = trade.aggressor_side.sign
        self._trade_signs.append(sign)

        if len(self._trade_signs) >= 4:
            signs = list(self._trade_signs)
            prod_sum = sum(signs[i] * signs[i - 1] for i in range(1, len(signs)))
            self.sign_autocorr = prod_sum / (len(signs) - 1)

        rem = trade.qty_lots
        b_size = self.config.vpin_bucket_volume_lots
        while rem > 0:
            space = b_size - self._bucket_total
            take = min(rem, space)
            if sign > 0:
                self._bucket_buy += take
            else:
                self._bucket_sell += take
            self._bucket_total += take
            rem -= take

            if self._bucket_total >= b_size:
                imb = abs(self._bucket_buy - self._bucket_sell) / float(b_size)
                signed_imb = (self._bucket_buy - self._bucket_sell) / float(b_size)
                self._vpin_abs_buckets.append(imb)
                self._vpin_signed_buckets.append(signed_imb)
                self._bucket_buy = 0
                self._bucket_sell = 0
                self._bucket_total = 0

        if self._vpin_abs_buckets:
            self.vpin = sum(self._vpin_abs_buckets) / len(self._vpin_abs_buckets)
            self.vpin_signed = sum(self._vpin_signed_buckets) / len(self._vpin_signed_buckets)
        elif self._bucket_total > 0:
            self.vpin = abs(self._bucket_buy - self._bucket_sell) / float(self._bucket_total) * 0.5
            self.vpin_signed = (self._bucket_buy - self._bucket_sell) / float(self._bucket_total) * 0.5

    def on_fill(self, fill: FillEvent) -> None:
        """Schedule post-fill markout evaluation at ``fill.timestamp + markout_horizon_sec``."""
        if not fill.is_maker:
            return
        self._pending_markouts.append(
            _PendingMarkout(
                mature_time=fill.timestamp + self.config.markout_horizon_sec,
                side_sign=fill.side.sign,
                fill_price=fill.price,
                qty_lots=fill.qty_lots,
            )
        )

    def _evaluate_markouts(self, timestamp: float, mid_price: float, tick_size: float) -> None:
        # Decay markout state smoothly over wall-clock time so widened quotes can recover
        # instead of locking out permanently when no new fills occur.
        if self._last_markout_decay_t is not None:
            dt = max(0.0, timestamp - self._last_markout_decay_t)
            if dt > 0.0:
                decay = math.exp(-dt / 8.0)
                self.ewma_markout_ticks *= decay
                self.adverse_selection_ticks = min(4.0, max(0.0, -self.ewma_markout_ticks))
        self._last_markout_decay_t = timestamp

        alpha = self.config.markout_ewma_alpha
        while self._pending_markouts and self._pending_markouts[0].mature_time <= timestamp:
            pm = self._pending_markouts.popleft()
            markout_ticks = pm.side_sign * (mid_price - pm.fill_price) / tick_size
            markout_ticks = max(-6.0, min(6.0, markout_ticks))
            self.ewma_markout_ticks = (1.0 - alpha) * self.ewma_markout_ticks + alpha * markout_ticks
            self.adverse_selection_ticks = min(4.0, max(0.0, -self.ewma_markout_ticks))

    def composite_toxicity(self) -> tuple[float, float]:
        """Return (scalar_toxicity in [0, 1], directional_toxicity in [-1, 1])."""
        vpin_excess = max(0.0, min(1.0, (self.vpin - 0.25) / 0.60))
        ofi_mag = abs(self.ofi_ewma)
        ac_pos = max(0.0, min(1.0, self.sign_autocorr))
        tox = max(0.0, min(1.0, 0.45 * vpin_excess + 0.25 * ofi_mag + 0.40 * ac_pos))

        directional = max(-1.0, min(1.0, 0.55 * self.vpin_signed + 0.45 * self.ofi_ewma))
        return tox, directional
