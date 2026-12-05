"""Abstract MarketMakerAgent interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.interface.types import (
    AgentAction,
    BookSnapshot,
    FillEvent,
    OrderAck,
    TradeEvent,
)


class MarketMakerAgent(ABC):
    """Protocol-agnostic market-making agent contract.

    All strategy implementations receive normalized market-data and execution
    callbacks and return high-level ``AgentAction`` intents. Outgoing actions
    must always pass through the ``RiskManager`` gateway before reaching any
    exchange or tournament venue.
    """

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id

    @abstractmethod
    def reset(self, seed: int, context: dict[str, Any] | None = None) -> None:
        """Reset all internal state for a new deterministic episode."""

    @abstractmethod
    def on_book_update(self, snapshot: BookSnapshot) -> list[AgentAction]:
        """Handle an order-book snapshot update."""

    @abstractmethod
    def on_trade(self, trade: TradeEvent) -> list[AgentAction]:
        """Handle a public trade print."""

    @abstractmethod
    def on_fill(self, fill: FillEvent) -> list[AgentAction]:
        """Handle a private fill notification."""

    @abstractmethod
    def on_timer(self, timestamp: float) -> list[AgentAction]:
        """Handle a periodic timer tick."""

    def on_order_ack(self, ack: OrderAck) -> None:
        """Handle an order acknowledgement or rejection (optional override)."""
        return None

    def on_cancel_rejected(
        self,
        client_order_id: str | None,
        order_id: int | None,
        reason: str,
    ) -> None:
        """Handle a local risk rejection of a cancel request (optional override)."""
        return None
