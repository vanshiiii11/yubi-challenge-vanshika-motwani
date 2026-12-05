"""Adapters connecting MarketMakerAgent implementations to internal or external venues.

The simulator uses ``SimulatorAdapter``, which places ``RiskManager`` strictly
between the strategy and the order gateway. For an external tournament whose
wire protocol is unknown ahead of time, ``ExternalTournamentAdapter`` defines
the minimal translation surface that must be implemented.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from src.interface.agent import MarketMakerAgent
from src.interface.types import (
    AgentAccountState,
    AgentAction,
    BookSnapshot,
    CancelIntent,
    FillEvent,
    OrderAck,
    OrderIntent,
    TradeEvent,
)
from src.risk.manager import RiskManager


class SimulatorAdapter:
    """Connects a ``MarketMakerAgent`` to the local exchange simulator through ``RiskManager``."""

    def __init__(
        self,
        agent: MarketMakerAgent,
        risk_manager: RiskManager,
        account: AgentAccountState,
        tick_size: float,
        lot_size: float,
    ) -> None:
        self.agent = agent
        self.risk_manager = risk_manager
        self.account = account
        self.tick_size = tick_size
        self.lot_size = lot_size
        self._last_snapshot: BookSnapshot | None = None

    def reset(self, seed: int, context: dict[str, Any] | None = None) -> None:
        """Reset agent, risk manager, and local account tracking."""
        self._last_snapshot = None
        self.risk_manager.reset()
        self.agent.reset(seed=seed, context=context)

    def handle_book_update(self, snapshot: BookSnapshot) -> list[AgentAction]:
        """Forward book update to strategy and filter actions through RiskManager."""
        self._last_snapshot = snapshot
        raw_actions = self.agent.on_book_update(snapshot)
        return self._filter(snapshot.timestamp, raw_actions)

    def handle_trade(self, trade: TradeEvent) -> list[AgentAction]:
        """Forward public trade to strategy and filter actions through RiskManager."""
        raw_actions = self.agent.on_trade(trade)
        return self._filter(trade.timestamp, raw_actions)

    def handle_fill(self, fill: FillEvent) -> list[AgentAction]:
        """Forward private fill to strategy and filter actions through RiskManager."""
        raw_actions = self.agent.on_fill(fill)
        return self._filter(fill.timestamp, raw_actions)

    def handle_timer(self, timestamp: float) -> list[AgentAction]:
        """Forward timer tick to strategy and filter actions through RiskManager."""
        raw_actions = self.agent.on_timer(timestamp)
        return self._filter(timestamp, raw_actions)

    def handle_order_ack(self, ack: OrderAck) -> None:
        """Forward exchange ack/reject to strategy."""
        self.agent.on_order_ack(ack)

    def _filter(self, timestamp: float, raw_actions: list[AgentAction]) -> list[AgentAction]:
        approved = self.risk_manager.evaluate_actions(
            timestamp=timestamp,
            actions=raw_actions,
            account=self.account,
            snapshot=self._last_snapshot,
            tick_size=self.tick_size,
            lot_size=self.lot_size,
        )
        approved_cids = {a.client_order_id for a in approved if isinstance(a, OrderIntent)}
        approved_cancels = {
            (a.order_id, a.client_order_id) for a in approved if isinstance(a, CancelIntent)
        }
        for act in raw_actions:
            if isinstance(act, OrderIntent) and act.client_order_id not in approved_cids:
                self.agent.on_order_ack(
                    OrderAck(
                        timestamp=timestamp,
                        client_order_id=act.client_order_id,
                        order_id=None,
                        accepted=False,
                        reason="risk_rejected",
                        side=act.side,
                        price_ticks=act.price_ticks,
                        qty_lots=0,
                    )
                )
            elif isinstance(act, CancelIntent) and (act.order_id, act.client_order_id) not in approved_cancels:
                self.agent.on_cancel_rejected(act.client_order_id, act.order_id, "risk_rejected")
        return approved


class ExternalTournamentAdapter(ABC):
    """Protocol-agnostic adapter template for an unknown external tournament harness.

    To integrate with a live or external evaluation API without modifying any
    strategy or risk code, subclass this adapter and implement the four abstract
    translation hooks:

    1. ``decode_book_message(raw_msg) -> BookSnapshot``:
       Map venue L2/L3 depth payload into ``BookSnapshot`` using integer ticks
       (``round(price / tick_size)``) and integer lots.
    2. ``decode_trade_message(raw_msg) -> TradeEvent``:
       Map venue public trade payload to ``TradeEvent``.
    3. ``decode_fill_message(raw_msg) -> FillEvent``:
       Map private execution reports to ``FillEvent`` and update ``self.account``.
    4. ``encode_action(action) -> Any``:
       Serialize ``OrderIntent`` / ``CancelIntent`` / ``CancelAllIntent`` into
       the venue's order-entry wire format before calling ``send_fn``.
    """

    def __init__(
        self,
        agent: MarketMakerAgent,
        risk_manager: RiskManager,
        tick_size: float,
        lot_size: float,
        send_fn: Callable[[Any], None] | None = None,
    ) -> None:
        self.agent = agent
        self.risk_manager = risk_manager
        self.tick_size = tick_size
        self.lot_size = lot_size
        self.send_fn = send_fn
        self.account = AgentAccountState(trader_id=agent.agent_id)
        self._last_snapshot: BookSnapshot | None = None

    def step(self, snapshot: BookSnapshot) -> list[AgentAction]:
        """Poll-style synchronous step: feed a normalized ``BookSnapshot`` and return risk-filtered actions."""
        if snapshot is None:
            return []
        self._last_snapshot = snapshot
        raw_actions = self.agent.on_book_update(snapshot)
        return self.risk_manager.evaluate_actions(
            timestamp=snapshot.timestamp,
            actions=raw_actions,
            account=self.account,
            snapshot=self._last_snapshot,
            tick_size=self.tick_size,
            lot_size=self.lot_size,
        )

    @abstractmethod
    def decode_book_message(self, raw_msg: Any) -> BookSnapshot:
        """Translate external book payload into ``BookSnapshot``."""

    @abstractmethod
    def decode_trade_message(self, raw_msg: Any) -> TradeEvent:
        """Translate external trade payload into ``TradeEvent``."""

    @abstractmethod
    def decode_fill_message(self, raw_msg: Any) -> FillEvent:
        """Translate external fill payload into ``FillEvent`` and reconcile ``self.account``."""

    @abstractmethod
    def encode_action(self, action: AgentAction) -> Any:
        """Translate ``AgentAction`` into the external venue's wire format."""

    def on_raw_book(self, raw_msg: Any) -> None:
        """Ingest external book payload, run strategy + risk, and dispatch safe orders."""
        snap = self.decode_book_message(raw_msg)
        self._last_snapshot = snap
        self._dispatch(snap.timestamp, self.agent.on_book_update(snap))

    def on_raw_trade(self, raw_msg: Any) -> None:
        """Ingest external trade payload, run strategy + risk, and dispatch safe orders."""
        trade = self.decode_trade_message(raw_msg)
        self._dispatch(trade.timestamp, self.agent.on_trade(trade))

    def on_raw_fill(self, raw_msg: Any) -> None:
        """Ingest external fill payload, run strategy + risk, and dispatch safe orders."""
        fill = self.decode_fill_message(raw_msg)
        self._dispatch(fill.timestamp, self.agent.on_fill(fill))

    def on_raw_timer(self, timestamp: float) -> None:
        """Handle external timer tick, run strategy + risk, and dispatch safe orders."""
        self._dispatch(timestamp, self.agent.on_timer(timestamp))

    def _dispatch(self, timestamp: float, raw_actions: list[AgentAction]) -> None:
        safe_actions = self.risk_manager.evaluate_actions(
            timestamp=timestamp,
            actions=raw_actions,
            account=self.account,
            snapshot=self._last_snapshot,
            tick_size=self.tick_size,
            lot_size=self.lot_size,
        )
        if self.send_fn is None:
            return
        for action in safe_actions:
            self.send_fn(self.encode_action(action))
