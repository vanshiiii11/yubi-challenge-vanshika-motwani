"""Configuration for the hard, non-bypassable risk gateway."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RiskConfig(BaseModel):
    """Hard risk limits enforced between any strategy and the order gateway."""

    max_abs_inventory_lots: int = Field(default=20, ge=1)
    max_notional: float = Field(default=3000.0, gt=0.0)
    max_order_size_lots: int = Field(default=5, ge=1)
    max_open_orders: int = Field(default=8, ge=1)
    max_message_rate_per_sec: int = Field(default=40, ge=2)
    max_drawdown: float = Field(default=60.0, gt=0.0)
    price_band_bps: float = Field(default=150.0, gt=0.0)
    flatten_on_kill_switch: bool = True
