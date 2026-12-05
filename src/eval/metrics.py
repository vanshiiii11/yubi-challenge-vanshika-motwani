"""Performance, microstructure, and PnL decomposition metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.interface.types import Regime
from src.sim.engine import AgentEpisodeResult, SimulationResult


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """Comprehensive evaluation metrics for one agent in one simulation episode."""

    seed: int
    agent_id: str
    dominant_regime: Regime
    total_pnl: float
    episode_sharpe: float
    episode_sortino: float
    max_drawdown: float
    num_fills: int
    total_volume_lots: int
    maker_volume_lots: int
    taker_volume_lots: int
    maker_ratio: float
    mean_abs_inventory: float
    max_abs_inventory: int
    pct_time_at_limit: float
    spread_capture: float
    adverse_selection_cost: float
    avg_markout_bps: float
    inventory_pnl: float
    net_fees: float
    kill_switch_triggered: bool
    risk_violation_count: int
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Aggregated statistics across a collection of episodes."""

    label: str
    n_episodes: int
    mean_pnl: float
    std_pnl: float
    ci95_low_pnl: float
    ci95_high_pnl: float
    mean_sharpe: float
    std_sharpe: float
    mean_sortino: float
    mean_max_drawdown: float
    mean_abs_inventory: float
    max_abs_inventory: int
    pct_time_at_limit: float
    mean_volume_lots: float
    mean_maker_ratio: float
    mean_spread_capture: float
    mean_adverse_selection: float
    mean_avg_markout_bps: float
    mean_inventory_pnl: float
    mean_net_fees: float
    kill_switch_rate: float
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float


def _interpolate_mid(mid_series: list[tuple[float, float]], target_t: float, fallback: float) -> float:
    if not mid_series:
        return fallback
    if target_t <= mid_series[0][0]:
        return mid_series[0][1]
    if target_t >= mid_series[-1][0]:
        return mid_series[-1][1]
    # Binary search
    lo, hi = 0, len(mid_series) - 1
    while lo + 1 < hi:
        mid_idx = (lo + hi) // 2
        if mid_series[mid_idx][0] <= target_t:
            lo = mid_idx
        else:
            hi = mid_idx
    t0, p0 = mid_series[lo]
    t1, p1 = mid_series[hi]
    if t1 <= t0:
        return p0
    w = (target_t - t0) / (t1 - t0)
    return p0 * (1.0 - w) + p1 * w


def compute_episode_metrics(
    sim_res: SimulationResult,
    agent_id: str,
    max_abs_inventory_lots: int,
    markout_horizon_sec: float = 1.5,
) -> EpisodeMetrics:
    """Compute exact PnL decomposition and risk/microstructure metrics for one episode."""
    ep: AgentEpisodeResult = sim_res.agent_results[agent_id]
    lot_size = sim_res.lot_size
    total_pnl = ep.final_equity

    # Equity step returns -> episode Sharpe, Sortino, Max Drawdown
    equities = [pt.equity for pt in ep.equity_curve]
    if len(equities) >= 3:
        diffs = np.diff(np.asarray(equities, dtype=np.float64))
        n_steps = len(diffs)
        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs, ddof=1)) if n_steps > 1 else 0.0
        sharpe = (mean_d / std_d * math.sqrt(n_steps)) if std_d > 1e-12 else 0.0

        downside = np.minimum(0.0, diffs)
        down_rms = float(math.sqrt(np.mean(downside * downside)))
        sortino = (mean_d / down_rms * math.sqrt(n_steps)) if down_rms > 1e-12 else (sharpe if mean_d >= 0 else 0.0)
    else:
        sharpe = 0.0
        sortino = 0.0

    peak = 0.0
    max_dd = 0.0
    for eq in equities:
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd

    # Inventory statistics
    invs = [abs(pt.inventory_lots) for pt in ep.equity_curve]
    mean_abs_inv = float(np.mean(invs)) if invs else 0.0
    max_abs_inv = max(invs) if invs else 0
    limit_thresh = max(1, int(0.9 * max_abs_inventory_lots))
    pct_at_limit = (
        100.0 * sum(1 for v in invs if v >= limit_thresh) / len(invs) if invs else 0.0
    )

    # Exact PnL Decomposition across fills
    spread_capture = 0.0
    adverse_selection_cost = 0.0
    markout_bps_sum = 0.0
    total_notional = 0.0

    for f in ep.fills:
        ref_mid = f.mid_at_fill if f.mid_at_fill is not None else f.fair_at_fill
        future_mid = _interpolate_mid(
            sim_res.mid_series,
            f.timestamp + markout_horizon_sec,
            ep.final_mark_price,
        )
        qty_units = f.qty_lots * lot_size
        s = f.side.sign

        # Spread captured relative to pre-trade mid
        sc = qty_units * s * (ref_mid - f.price)
        # Adverse selection: post-fill price movement against our passive fill
        # If we bought (+1) and mid drops, (future_mid - ref_mid) < 0 -> positive AS cost
        as_cost = -qty_units * s * (future_mid - ref_mid)
        markout_dollar = qty_units * s * (future_mid - f.price)

        spread_capture += sc
        adverse_selection_cost += as_cost
        notional = qty_units * f.price
        total_notional += notional
        markout_bps_sum += markout_dollar

    net_fees = ep.account.fees_paid
    # Exact accounting reconciliation:
    # total_pnl == spread_capture - adverse_selection_cost + inventory_pnl - net_fees
    inventory_pnl = total_pnl - (spread_capture - adverse_selection_cost - net_fees)
    avg_markout_bps = (markout_bps_sum / total_notional * 1e4) if total_notional > 0 else 0.0

    # Decision latency percentiles (nanoseconds -> microseconds)
    if ep.decision_latencies_ns:
        lat_us = np.asarray(ep.decision_latencies_ns, dtype=np.float64) / 1000.0
        p50_us = float(np.percentile(lat_us, 50))
        p95_us = float(np.percentile(lat_us, 95))
        p99_us = float(np.percentile(lat_us, 99))
    else:
        p50_us = p95_us = p99_us = 0.0

    total_vol = ep.account.realized_volume_lots
    maker_ratio = (ep.account.maker_volume_lots / total_vol) if total_vol > 0 else 0.0

    return EpisodeMetrics(
        seed=sim_res.seed,
        agent_id=agent_id,
        dominant_regime=sim_res.dominant_regime,
        total_pnl=total_pnl,
        episode_sharpe=sharpe,
        episode_sortino=sortino,
        max_drawdown=max_dd,
        num_fills=len(ep.fills),
        total_volume_lots=total_vol,
        maker_volume_lots=ep.account.maker_volume_lots,
        taker_volume_lots=ep.account.taker_volume_lots,
        maker_ratio=maker_ratio,
        mean_abs_inventory=mean_abs_inv,
        max_abs_inventory=max_abs_inv,
        pct_time_at_limit=pct_at_limit,
        spread_capture=spread_capture,
        adverse_selection_cost=adverse_selection_cost,
        avg_markout_bps=avg_markout_bps,
        inventory_pnl=inventory_pnl,
        net_fees=net_fees,
        kill_switch_triggered=ep.kill_switch_triggered,
        risk_violation_count=len(ep.risk_violations),
        p50_latency_us=p50_us,
        p95_latency_us=p95_us,
        p99_latency_us=p99_us,
    )


def aggregate_metrics(
    label: str,
    episodes: list[EpisodeMetrics],
    bootstrap_seed: int = 42,
) -> AggregateMetrics:
    """Aggregate metrics across episodes with deterministic bootstrap 95% CI on PnL."""
    if not episodes:
        raise ValueError("Cannot aggregate empty episode list")

    pnls = np.asarray([e.total_pnl for e in episodes], dtype=np.float64)
    sharpes = np.asarray([e.episode_sharpe for e in episodes], dtype=np.float64)
    sortinos = np.asarray([e.episode_sortino for e in episodes], dtype=np.float64)

    mean_pnl = float(np.mean(pnls))
    std_pnl = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0

    if len(pnls) > 1:
        rng = np.random.default_rng(bootstrap_seed)
        idx = rng.integers(0, len(pnls), size=(500, len(pnls)))
        boot_means = np.mean(pnls[idx], axis=1)
        ci_low = float(np.percentile(boot_means, 2.5))
        ci_high = float(np.percentile(boot_means, 97.5))
    else:
        ci_low = ci_high = mean_pnl

    return AggregateMetrics(
        label=label,
        n_episodes=len(episodes),
        mean_pnl=mean_pnl,
        std_pnl=std_pnl,
        ci95_low_pnl=ci_low,
        ci95_high_pnl=ci_high,
        mean_sharpe=float(np.mean(sharpes)),
        std_sharpe=float(np.std(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0,
        mean_sortino=float(np.mean(sortinos)),
        mean_max_drawdown=float(np.mean([e.max_drawdown for e in episodes])),
        mean_abs_inventory=float(np.mean([e.mean_abs_inventory for e in episodes])),
        max_abs_inventory=max(e.max_abs_inventory for e in episodes),
        pct_time_at_limit=float(np.mean([e.pct_time_at_limit for e in episodes])),
        mean_volume_lots=float(np.mean([e.total_volume_lots for e in episodes])),
        mean_maker_ratio=float(np.mean([e.maker_ratio for e in episodes])),
        mean_spread_capture=float(np.mean([e.spread_capture for e in episodes])),
        mean_adverse_selection=float(np.mean([e.adverse_selection_cost for e in episodes])),
        mean_avg_markout_bps=float(np.mean([e.avg_markout_bps for e in episodes])),
        mean_inventory_pnl=float(np.mean([e.inventory_pnl for e in episodes])),
        mean_net_fees=float(np.mean([e.net_fees for e in episodes])),
        kill_switch_rate=float(np.mean([1.0 if e.kill_switch_triggered else 0.0 for e in episodes])),
        p50_latency_us=float(np.median([e.p50_latency_us for e in episodes])),
        p95_latency_us=float(np.median([e.p95_latency_us for e in episodes])),
        p99_latency_us=float(np.median([e.p99_latency_us for e in episodes])),
    )
