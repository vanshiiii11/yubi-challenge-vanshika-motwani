"""Configuration models for the event-driven exchange simulator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.interface.types import Regime


class FeeConfig(BaseModel):
    """Maker/taker fee schedule in basis points (negative means rebate)."""

    maker_fee_bps: float = Field(default=-0.2, description="Maker fee in bps (negative = rebate).")
    taker_fee_bps: float = Field(default=1.5, description="Taker fee in bps.")


class RegimeParams(BaseModel):
    """Parameters governing latent fair value and toxic flow in a single regime."""

    vol_per_sqrt_sec: float = Field(gt=0.0)
    jump_rate_per_sec: float = Field(ge=0.0)
    jump_std_bps: float = Field(ge=0.0)
    toxic_burst_rate_per_sec: float = Field(ge=0.0)
    noise_rate_per_sec: float = Field(gt=0.0)
    informed_rate_per_sec: float = Field(ge=0.0)
    momentum_rate_per_sec: float = Field(ge=0.0)


class FairValueConfig(BaseModel):
    """Latent fair-value process configuration."""

    initial_price: float = Field(default=100.0, gt=0.0)
    drift_per_sec: float = Field(default=0.0)
    dt_sec: float = Field(default=0.05, gt=0.0)
    initial_regime: Regime | None = None
    forced_regime: Regime | None = None
    regime_stay_prob_per_sec: float = Field(default=0.985, gt=0.0, le=1.0)
    calm: RegimeParams = Field(
        default_factory=lambda: RegimeParams(
            vol_per_sqrt_sec=0.00030,
            jump_rate_per_sec=0.008,
            jump_std_bps=7.0,
            toxic_burst_rate_per_sec=0.012,
            noise_rate_per_sec=16.0,
            informed_rate_per_sec=0.65,
            momentum_rate_per_sec=0.50,
        )
    )
    volatile: RegimeParams = Field(
        default_factory=lambda: RegimeParams(
            vol_per_sqrt_sec=0.00075,
            jump_rate_per_sec=0.035,
            jump_std_bps=16.0,
            toxic_burst_rate_per_sec=0.040,
            noise_rate_per_sec=20.0,
            informed_rate_per_sec=1.60,
            momentum_rate_per_sec=1.30,
        )
    )
    crisis: RegimeParams = Field(
        default_factory=lambda: RegimeParams(
            vol_per_sqrt_sec=0.00150,
            jump_rate_per_sec=0.09,
            jump_std_bps=30.0,
            toxic_burst_rate_per_sec=0.085,
            noise_rate_per_sec=22.0,
            informed_rate_per_sec=3.20,
            momentum_rate_per_sec=2.40,
        )
    )

    def params_for(self, regime: Regime) -> RegimeParams:
        """Return parameters for the requested regime."""
        if regime is Regime.CALM:
            return self.calm
        if regime is Regime.VOLATILE:
            return self.volatile
        return self.crisis


class LatencyConfig(BaseModel):
    """Network and matching-engine latency settings in seconds."""

    feed_latency_sec: float = Field(default=0.005, ge=0.0)
    agent_latency_sec: float = Field(default=0.010, ge=0.0)
    latency_jitter_sec: float = Field(default=0.002, ge=0.0)


class TraderConfig(BaseModel):
    """Background trader behavior parameters."""

    informed_horizon_sec: float = Field(default=0.9, gt=0.0)
    informed_edge_ticks: float = Field(default=2.0, ge=0.0)
    informed_qty_lots: int = Field(default=3, ge=1)
    noise_market_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    noise_max_qty_lots: int = Field(default=3, ge=1)
    anchor_levels: int = Field(default=4, ge=1)
    anchor_qty_lots: int = Field(default=6, ge=1)
    anchor_half_spread_ticks: int = Field(default=3, ge=1)
    anchor_refresh_sec: float = Field(default=0.25, gt=0.0)
    toxic_sweep_orders: int = Field(default=5, ge=1)
    toxic_sweep_qty_lots: int = Field(default=4, ge=1)
    stuffing_burst_msgs: int = Field(default=10, ge=1)


class SimConfig(BaseModel):
    """Top-level exchange simulator configuration."""

    duration_sec: float = Field(default=120.0, gt=0.0)
    tick_size: float = Field(default=0.01, gt=0.0)
    lot_size: float = Field(default=1.0, gt=0.0)
    timer_interval_sec: float = Field(default=0.25, gt=0.0)
    snapshot_depth: int = Field(default=5, ge=1)
    stp_mode: Literal["cancel_newest", "cancel_oldest"] = "cancel_newest"
    fees: FeeConfig = Field(default_factory=FeeConfig)
    fair_value: FairValueConfig = Field(default_factory=FairValueConfig)
    latency: LatencyConfig = Field(default_factory=LatencyConfig)
    traders: TraderConfig = Field(default_factory=TraderConfig)
    enable_anchor_liquidity: bool = True
    # Optional stress overrides
    informed_rate_multiplier: float = Field(default=1.0, ge=0.0)
    vol_multiplier: float = Field(default=1.0, gt=0.0)
    toxic_multiplier: float = Field(default=1.0, ge=0.0)
