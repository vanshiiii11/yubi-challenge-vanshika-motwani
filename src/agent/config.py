"""Configuration models for market-making agents."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Tunable parameters for the adaptive Avellaneda-Stoikov market-making agent."""

    # Core Avellaneda-Stoikov parameters (consistent dollar/tick units; kappa in 1/dollar)
    gamma_base: float = Field(default=0.26, gt=0.0)
    effective_tau_sec: float = Field(default=3.5, gt=0.0)
    use_remaining_horizon: bool = False
    kappa_default: float = Field(default=260.0, gt=1.0)
    kappa_min: float = Field(default=150.0, gt=1.0)
    kappa_max: float = Field(default=500.0, gt=10.0)
    kappa_ewma_alpha: float = Field(default=0.08, gt=0.0, le=1.0)

    # Sizing & bounds
    base_order_size_lots: int = Field(default=3, ge=1)
    min_order_size_lots: int = Field(default=1, ge=1)
    max_abs_inventory_lots: int = Field(default=20, ge=1)
    min_half_spread_ticks: int = Field(default=1, ge=1)
    max_half_spread_ticks: int = Field(default=20, ge=2)

    # Online volatility estimation
    vol_sample_interval_sec: float = Field(default=0.40, gt=0.01)
    vol_fast_alpha: float = Field(default=0.22, gt=0.0, le=1.0)
    vol_slow_alpha: float = Field(default=0.05, gt=0.0, le=1.0)
    vol_default_per_sqrt_sec: float = Field(default=0.00040, gt=0.0)
    vol_winsor_mult: float = Field(default=4.0, gt=1.0)

    # Regime detector (threshold + hysteresis)
    regime_volatile_ratio: float = Field(default=1.45, gt=1.0)
    regime_crisis_ratio: float = Field(default=2.35, gt=1.1)
    gamma_volatile_mult: float = Field(default=1.35, ge=1.0)
    gamma_crisis_mult: float = Field(default=2.80, ge=1.0)
    spread_floor_calm_ticks: int = Field(default=2, ge=1)
    spread_floor_volatile_ticks: int = Field(default=2, ge=1)
    spread_floor_crisis_ticks: int = Field(default=5, ge=1)

    # Toxicity detection (OFI, VPIN, autocorrelation, markout)
    vpin_bucket_volume_lots: int = Field(default=18, ge=2)
    vpin_window_buckets: int = Field(default=12, ge=2)
    ofi_ewma_alpha: float = Field(default=0.22, gt=0.0, le=1.0)
    autocorr_window_trades: int = Field(default=24, ge=4)
    markout_horizon_sec: float = Field(default=1.5, gt=0.0)
    markout_ewma_alpha: float = Field(default=0.18, gt=0.0, le=1.0)

    # Toxicity -> quoting response
    tox_spread_mult: float = Field(default=1.0, ge=0.0)
    as_feedback_gain: float = Field(default=0.65, ge=0.0)
    tox_skew_ticks: float = Field(default=2.0, ge=0.0)
    tox_size_decay: float = Field(default=0.55, ge=0.0, le=0.95)
    tox_pull_threshold: float = Field(default=0.84, gt=0.1, le=1.0)
    inventory_size_decay: float = Field(default=0.65, ge=0.0, le=0.98)

    # Anti-gaming & queue priority preservation
    jump_sigma_threshold: float = Field(default=4.5, gt=1.0)
    jump_cooldown_sec: float = Field(default=0.25, ge=0.0)
    reprice_threshold_ticks: int = Field(default=1, ge=0)
    stale_feed_timeout_sec: float = Field(default=2.5, gt=0.0)
    quote_refresh_sec: float = Field(default=0.25, gt=0.0)

    # Ablation flags
    enable_toxicity: bool = True
    enable_regime: bool = True
    enable_as_feedback: bool = True
    enable_anti_gaming: bool = True
