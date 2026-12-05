"""Core domain types and data contracts for market making and simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class Side(str, Enum):
    """Order or trade side."""

    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        """Return +1 for BUY, -1 for SELL."""
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> Side:
        """Return the opposite side."""
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(str, Enum):
    """Supported order types."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"


class TimeInForce(str, Enum):
    """Supported time-in-force policies."""

    GTC = "GTC"
    IOC = "IOC"


class Regime(str, Enum):
    """Latent or detected volatility regime."""

    CALM = "calm"
    VOLATILE = "volatile"
    CRISIS = "crisis"


@dataclass(frozen=True, slots=True)
class BookLevel:
    """Aggregated price level on one side of the order book."""

    price_ticks: int
    price: float
    qty_lots: int
    order_count: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Point-in-time market data snapshot delivered to agents."""

    timestamp: float
    sequence_id: int
    tick_size: float
    lot_size: float
    best_bid_ticks: int | None
    best_ask_ticks: int | None
    best_bid: float | None
    best_ask: float | None
    mid_price: float | None
    spread_ticks: int | None
    bid_levels: tuple[BookLevel, ...] = ()
    ask_levels: tuple[BookLevel, ...] = ()
    last_trade_price: float | None = None

    @property
    def is_two_sided(self) -> bool:
        """True if both bid and ask sides have liquidity."""
        return self.best_bid_ticks is not None and self.best_ask_ticks is not None

    @property
    def is_empty(self) -> bool:
        """True if neither side has liquidity."""
        return self.best_bid_ticks is None and self.best_ask_ticks is None


@dataclass(frozen=True, slots=True)
class TradeEvent:
    """Public trade print generated when an aggressive order matches."""

    timestamp: float
    sequence_id: int
    price_ticks: int
    price: float
    qty_lots: int
    aggressor_side: Side


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Private execution report delivered to the filling participant."""

    timestamp: float
    order_id: int
    client_order_id: str
    side: Side
    price_ticks: int
    price: float
    qty_lots: int
    remaining_lots: int
    fee: float
    is_maker: bool
    mid_at_fill: float | None
    fair_at_fill: float | None = None


@dataclass(frozen=True, slots=True)
class OrderAck:
    """Order acknowledgement or rejection delivered to the agent."""

    timestamp: float
    client_order_id: str
    order_id: int | None
    accepted: bool
    reason: str = ""
    side: Side | None = None
    price_ticks: int | None = None
    qty_lots: int = 0


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """Instruction to submit a new limit or market order."""

    client_order_id: str
    side: Side
    order_type: OrderType
    qty_lots: int
    price_ticks: int | None = None
    time_in_force: TimeInForce = TimeInForce.GTC
    post_only: bool = False
    kind: Literal["ORDER"] = "ORDER"


@dataclass(frozen=True, slots=True)
class CancelIntent:
    """Instruction to cancel a specific open order."""

    order_id: int | None = None
    client_order_id: str | None = None
    kind: Literal["CANCEL"] = "CANCEL"


@dataclass(frozen=True, slots=True)
class CancelAllIntent:
    """Instruction to cancel all open orders belonging to the agent."""

    reason: str = ""
    kind: Literal["CANCEL_ALL"] = "CANCEL_ALL"


AgentAction = OrderIntent | CancelIntent | CancelAllIntent


@dataclass(frozen=True, slots=True)
class RiskViolation:
    """Structured audit log entry emitted whenever the risk layer modifies or blocks an action."""

    timestamp: float
    rule: str
    disposition: Literal["CLIPPED", "REJECTED", "KILL_SWITCH", "FLATTEN"]
    detail: str
    original_action: str


@dataclass(slots=True)
class AgentAccountState:
    """Real-time position, cash, and open-order tracking for one participant."""

    trader_id: str
    cash: float = 0.0
    inventory_lots: int = 0
    fees_paid: float = 0.0
    realized_volume_lots: int = 0
    maker_volume_lots: int = 0
    taker_volume_lots: int = 0
    open_orders: dict[int, tuple[Side, int, int]] = field(default_factory=dict)
    # maps order_id -> (side, price_ticks, remaining_lots)
    pending_orders: dict[str, tuple[Side, int]] = field(default_factory=dict)
    # maps client_order_id -> (side, qty_lots) while in flight to matching engine
    client_to_exchange_id: dict[str, int] = field(default_factory=dict)

    def mark_to_market(self, mark_price: float, lot_size: float = 1.0) -> float:
        """Exact accounting identity: cash + inventory * lot_size * mark_price."""
        return self.cash + (self.inventory_lots * lot_size * mark_price)

    def open_buy_lots(self) -> int:
        """Total resting buy quantity in lots."""
        return sum(qty for side, _, qty in self.open_orders.values() if side is Side.BUY)

    def open_sell_lots(self) -> int:
        """Total resting sell quantity in lots."""
        return sum(qty for side, _, qty in self.open_orders.values() if side is Side.SELL)

    def pending_buy_lots(self) -> int:
        """Total in-flight buy quantity in lots."""
        return sum(qty for side, qty in self.pending_orders.values() if side is Side.BUY)

    def pending_sell_lots(self) -> int:
        """Total in-flight sell quantity in lots."""
        return sum(qty for side, qty in self.pending_orders.values() if side is Side.SELL)
