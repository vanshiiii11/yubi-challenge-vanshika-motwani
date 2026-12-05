"""Baseline and opponent market-making agents for evaluation and tournaments."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from src.interface.agent import MarketMakerAgent
from src.interface.types import (
    AgentAction,
    BookSnapshot,
    CancelAllIntent,
    CancelIntent,
    FillEvent,
    OrderAck,
    OrderIntent,
    OrderType,
    Side,
    TimeInForce,
    TradeEvent,
)


@dataclass(slots=True)
class _TrackedQuote:
    client_order_id: str
    order_id: int | None
    price_ticks: int
    qty_lots: int


class _QuoteManagerMixin:
    """Helper mixin that manages one resting bid and one resting ask with cancel-replace."""

    agent_id: str

    def _init_quote_state(self) -> None:
        self._seq: int = 0
        self._inventory_lots: int = 0
        self._active_bid: _TrackedQuote | None = None
        self._active_ask: _TrackedQuote | None = None
        self._cancelled_quotes: dict[str, tuple[Side, _TrackedQuote]] = {}
        self._orphan_cancels: list[tuple[Side, _TrackedQuote]] = []
        self._sent_msg_times: deque[float] = deque()
        self._last_snapshot: BookSnapshot | None = None

    def _next_cid(self, tag: str) -> str:
        self._seq += 1
        return f"{self.agent_id}_{tag}_{self._seq}"

    def _budget_available(self, timestamp: float, needed: int, cap: int = 34) -> bool:
        cutoff = timestamp - 1.0
        while self._sent_msg_times and self._sent_msg_times[0] <= cutoff:
            self._sent_msg_times.popleft()
        return (len(self._sent_msg_times) + needed) <= cap

    def _record_sent(self, timestamp: float, count: int) -> None:
        for _ in range(count):
            self._sent_msg_times.append(timestamp)

    def _flush_orphan_cancels(self, timestamp: float) -> list[AgentAction]:
        actions: list[AgentAction] = []
        while self._orphan_cancels and self._budget_available(timestamp, 1, cap=38):
            side, q = self._orphan_cancels.pop(0)
            self._cancelled_quotes[q.client_order_id] = (side, q)
            self._record_sent(timestamp, 1)
            actions.append(CancelIntent(order_id=q.order_id, client_order_id=q.client_order_id))
        return actions

    def on_cancel_rejected(
        self,
        client_order_id: str | None,
        order_id: int | None,
        reason: str,
    ) -> None:
        """Restore or queue retry for any resting quote whose cancel was rejected."""
        if client_order_id and client_order_id in self._cancelled_quotes:
            side, q = self._cancelled_quotes.pop(client_order_id)
            if side is Side.BUY and self._active_bid is None:
                self._active_bid = q
            elif side is Side.SELL and self._active_ask is None:
                self._active_ask = q
            else:
                self._orphan_cancels.append((side, q))

    def _handle_ack_base(self, ack: OrderAck) -> None:
        if ack.accepted and ack.order_id is not None:
            if self._active_bid is not None and self._active_bid.client_order_id == ack.client_order_id:
                self._active_bid.order_id = ack.order_id
                if ack.qty_lots > 0:
                    self._active_bid.qty_lots = ack.qty_lots
            elif self._active_ask is not None and self._active_ask.client_order_id == ack.client_order_id:
                self._active_ask.order_id = ack.order_id
                if ack.qty_lots > 0:
                    self._active_ask.qty_lots = ack.qty_lots
        else:
            if self._active_bid is not None and self._active_bid.client_order_id == ack.client_order_id:
                self._active_bid = None
            elif self._active_ask is not None and self._active_ask.client_order_id == ack.client_order_id:
                self._active_ask = None

    def _handle_fill_base(self, fill: FillEvent) -> None:
        self._inventory_lots += fill.side.sign * fill.qty_lots
        if fill.remaining_lots == 0:
            if self._active_bid is not None and (
                self._active_bid.order_id == fill.order_id
                or self._active_bid.client_order_id == fill.client_order_id
            ):
                self._active_bid = None
            elif self._active_ask is not None and (
                self._active_ask.order_id == fill.order_id
                or self._active_ask.client_order_id == fill.client_order_id
            ):
                self._active_ask = None
        else:
            if self._active_bid is not None and self._active_bid.order_id == fill.order_id:
                self._active_bid.qty_lots = fill.remaining_lots
            elif self._active_ask is not None and self._active_ask.order_id == fill.order_id:
                self._active_ask.qty_lots = fill.remaining_lots

    def _sync_quotes(
        self,
        target_bid_ticks: int | None,
        bid_qty: int,
        target_ask_ticks: int | None,
        ask_qty: int,
        reprice_threshold_ticks: int = 1,
    ) -> list[AgentAction]:
        actions: list[AgentAction] = []

        # Safety: never emit crossed quotes
        if target_bid_ticks is not None and target_ask_ticks is not None:
            if target_bid_ticks >= target_ask_ticks:
                mid_t = (target_bid_ticks + target_ask_ticks) // 2
                target_bid_ticks = max(1, mid_t - 1)
                target_ask_ticks = max(target_bid_ticks + 2, mid_t + 1)

        # Cancel-replace bid
        actions.extend(
            self._sync_side(
                side=Side.BUY,
                current=self._active_bid,
                target_px=target_bid_ticks,
                target_qty=bid_qty,
                reprice_threshold_ticks=reprice_threshold_ticks,
            )
        )
        # Cancel-replace ask
        actions.extend(
            self._sync_side(
                side=Side.SELL,
                current=self._active_ask,
                target_px=target_ask_ticks,
                target_qty=ask_qty,
                reprice_threshold_ticks=reprice_threshold_ticks,
            )
        )
        return actions

    def _sync_side(
        self,
        side: Side,
        current: _TrackedQuote | None,
        target_px: int | None,
        target_qty: int,
        reprice_threshold_ticks: int,
        timestamp: float | None = None,
    ) -> list[AgentAction]:
        actions: list[AgentAction] = []
        if target_px is None or target_px <= 0 or target_qty <= 0:
            if current is not None:
                if timestamp is not None and not self._budget_available(timestamp, 1, cap=36):
                    return actions
                if timestamp is not None:
                    self._record_sent(timestamp, 1)
                self._cancelled_quotes[current.client_order_id] = (side, current)
                actions.append(
                    CancelIntent(order_id=current.order_id, client_order_id=current.client_order_id)
                )
                if side is Side.BUY:
                    self._active_bid = None
                else:
                    self._active_ask = None
            return actions

        if current is not None:
            px_diff = abs(current.price_ticks - target_px)
            qty_diff = abs(current.qty_lots - target_qty)
            if px_diff < max(1, reprice_threshold_ticks) and qty_diff == 0:
                return actions
            if timestamp is not None and not self._budget_available(timestamp, 2, cap=34):
                return actions
            if timestamp is not None:
                self._record_sent(timestamp, 2)
            self._cancelled_quotes[current.client_order_id] = (side, current)
            actions.append(
                CancelIntent(order_id=current.order_id, client_order_id=current.client_order_id)
            )
            if side is Side.BUY:
                self._active_bid = None
            else:
                self._active_ask = None
        else:
            if timestamp is not None and not self._budget_available(timestamp, 1, cap=34):
                return actions
            if timestamp is not None:
                self._record_sent(timestamp, 1)

        cid = self._next_cid("b" if side is Side.BUY else "s")
        tracked = _TrackedQuote(cid, None, target_px, target_qty)
        if side is Side.BUY:
            self._active_bid = tracked
        else:
            self._active_ask = tracked

        actions.append(
            OrderIntent(
                client_order_id=cid,
                side=side,
                order_type=OrderType.LIMIT,
                qty_lots=target_qty,
                price_ticks=target_px,
                time_in_force=TimeInForce.GTC,
                post_only=True,
            )
        )
        return actions

    def _pull_all(self, reason: str = "pull") -> list[AgentAction]:
        if self._active_bid is None and self._active_ask is None:
            return []
        self._active_bid = None
        self._active_ask = None
        return [CancelAllIntent(reason=reason)]


class NaiveFixedSpreadAgent(_QuoteManagerMixin, MarketMakerAgent):
    """Ablation baseline (a) / opponent: symmetric fixed spread around mid."""

    def __init__(
        self,
        agent_id: str = "naive_fixed",
        half_spread_ticks: int = 2,
        order_size_lots: int = 2,
        max_abs_inventory_lots: int = 20,
    ) -> None:
        super().__init__(agent_id)
        self.half_spread_ticks = half_spread_ticks
        self.order_size_lots = order_size_lots
        self.max_abs_inventory_lots = max_abs_inventory_lots
        self._init_quote_state()

    def reset(self, seed: int, context: dict[str, Any] | None = None) -> None:
        self._init_quote_state()
        if context and "max_abs_inventory_lots" in context:
            self.max_abs_inventory_lots = int(context["max_abs_inventory_lots"])

    def on_order_ack(self, ack: OrderAck) -> None:
        self._handle_ack_base(ack)

    def on_fill(self, fill: FillEvent) -> list[AgentAction]:
        self._handle_fill_base(fill)
        return []

    def on_trade(self, trade: TradeEvent) -> list[AgentAction]:
        return []

    def on_timer(self, timestamp: float) -> list[AgentAction]:
        if self._last_snapshot is None:
            return []
        return self._quote_from_snapshot(self._last_snapshot)

    def on_book_update(self, snapshot: BookSnapshot) -> list[AgentAction]:
        self._last_snapshot = snapshot
        return self._quote_from_snapshot(snapshot)

    def _quote_from_snapshot(self, snap: BookSnapshot) -> list[AgentAction]:
        if not snap.is_two_sided or snap.mid_price is None:
            return self._pull_all("missing_two_sided")
        mid_ticks = int(round(snap.mid_price / snap.tick_size))
        bid_px = max(1, mid_ticks - self.half_spread_ticks)
        ask_px = max(bid_px + 2, mid_ticks + self.half_spread_ticks)
        bid_qty = self.order_size_lots if self._inventory_lots < self.max_abs_inventory_lots else 0
        ask_qty = self.order_size_lots if self._inventory_lots > -self.max_abs_inventory_lots else 0
        return self._sync_quotes(bid_px, bid_qty, ask_px, ask_qty, reprice_threshold_ticks=1)


class InventorySkewAgent(_QuoteManagerMixin, MarketMakerAgent):
    """Opponent bot: fixed spread with linear inventory skew."""

    def __init__(
        self,
        agent_id: str = "inv_skew",
        half_spread_ticks: int = 2,
        skew_ticks_per_lot: float = 0.25,
        order_size_lots: int = 2,
        max_abs_inventory_lots: int = 20,
    ) -> None:
        super().__init__(agent_id)
        self.half_spread_ticks = half_spread_ticks
        self.skew_ticks_per_lot = skew_ticks_per_lot
        self.order_size_lots = order_size_lots
        self.max_abs_inventory_lots = max_abs_inventory_lots
        self._init_quote_state()

    def reset(self, seed: int, context: dict[str, Any] | None = None) -> None:
        self._init_quote_state()
        if context and "max_abs_inventory_lots" in context:
            self.max_abs_inventory_lots = int(context["max_abs_inventory_lots"])

    def on_order_ack(self, ack: OrderAck) -> None:
        self._handle_ack_base(ack)

    def on_fill(self, fill: FillEvent) -> list[AgentAction]:
        self._handle_fill_base(fill)
        return []

    def on_trade(self, trade: TradeEvent) -> list[AgentAction]:
        return []

    def on_timer(self, timestamp: float) -> list[AgentAction]:
        if self._last_snapshot is None:
            return []
        return self._quote(self._last_snapshot)

    def on_book_update(self, snapshot: BookSnapshot) -> list[AgentAction]:
        self._last_snapshot = snapshot
        return self._quote(snapshot)

    def _quote(self, snap: BookSnapshot) -> list[AgentAction]:
        if not snap.is_two_sided or snap.mid_price is None:
            return self._pull_all("missing_two_sided")
        mid_ticks = snap.mid_price / snap.tick_size
        res_ticks = mid_ticks - self._inventory_lots * self.skew_ticks_per_lot
        bid_px = max(1, int(math.floor(res_ticks - self.half_spread_ticks)))
        ask_px = max(bid_px + 2, int(math.ceil(res_ticks + self.half_spread_ticks)))
        bid_qty = self.order_size_lots if self._inventory_lots < self.max_abs_inventory_lots else 0
        ask_qty = self.order_size_lots if self._inventory_lots > -self.max_abs_inventory_lots else 0
        return self._sync_quotes(bid_px, bid_qty, ask_px, ask_qty, reprice_threshold_ticks=1)


class AggressiveUndercutterAgent(_QuoteManagerMixin, MarketMakerAgent):
    """Opponent bot: pennies inside wide spreads to steal queue priority."""

    def __init__(
        self,
        agent_id: str = "aggressive_undercutter",
        order_size_lots: int = 2,
        skew_ticks_per_lot: float = 0.15,
        max_abs_inventory_lots: int = 20,
    ) -> None:
        super().__init__(agent_id)
        self.order_size_lots = order_size_lots
        self.skew_ticks_per_lot = skew_ticks_per_lot
        self.max_abs_inventory_lots = max_abs_inventory_lots
        self._init_quote_state()

    def reset(self, seed: int, context: dict[str, Any] | None = None) -> None:
        self._init_quote_state()
        if context and "max_abs_inventory_lots" in context:
            self.max_abs_inventory_lots = int(context["max_abs_inventory_lots"])

    def on_order_ack(self, ack: OrderAck) -> None:
        self._handle_ack_base(ack)

    def on_fill(self, fill: FillEvent) -> list[AgentAction]:
        self._handle_fill_base(fill)
        return []

    def on_trade(self, trade: TradeEvent) -> list[AgentAction]:
        return []

    def on_timer(self, timestamp: float) -> list[AgentAction]:
        if self._last_snapshot is None:
            return []
        return self._quote(self._last_snapshot)

    def on_book_update(self, snapshot: BookSnapshot) -> list[AgentAction]:
        self._last_snapshot = snapshot
        return self._quote(snapshot)

    def _quote(self, snap: BookSnapshot) -> list[AgentAction]:
        if (
            not snap.is_two_sided
            or snap.best_bid_ticks is None
            or snap.best_ask_ticks is None
            or snap.spread_ticks is None
        ):
            return self._pull_all("missing_two_sided")

        # Penny inside BBO when spread >= 3 ticks, else join BBO with slight inv bias
        if snap.spread_ticks >= 3:
            bid_px = snap.best_bid_ticks + 1
            ask_px = snap.best_ask_ticks - 1
        else:
            bid_px = snap.best_bid_ticks
            ask_px = snap.best_ask_ticks

        if self._inventory_lots > 3:
            bid_px = max(1, bid_px - 1)
        elif self._inventory_lots < -3:
            ask_px = ask_px + 1

        if bid_px >= ask_px:
            mid_t = (bid_px + ask_px) // 2
            bid_px = max(1, mid_t - 1)
            ask_px = max(bid_px + 2, mid_t + 1)

        bid_qty = self.order_size_lots if self._inventory_lots < self.max_abs_inventory_lots else 0
        ask_qty = self.order_size_lots if self._inventory_lots > -self.max_abs_inventory_lots else 0
        return self._sync_quotes(bid_px, bid_qty, ask_px, ask_qty, reprice_threshold_ticks=1)


class LegacyV1Agent(_QuoteManagerMixin, MarketMakerAgent):
    """Older v1 agent: plain Avellaneda-Stoikov without toxicity, regime, or anti-gaming."""

    def __init__(
        self,
        agent_id: str = "legacy_v1",
        gamma: float = 0.50,
        kappa: float = 160.0,
        tau_sec: float = 6.0,
        order_size_lots: int = 2,
        max_abs_inventory_lots: int = 20,
    ) -> None:
        super().__init__(agent_id)
        self.gamma = gamma
        self.kappa = kappa
        self.tau_sec = tau_sec
        self.order_size_lots = order_size_lots
        self.max_abs_inventory_lots = max_abs_inventory_lots
        self._init_quote_state()
        self._sigma: float = 0.0005
        self._last_mid: float | None = None
        self._last_mid_t: float | None = None

    def reset(self, seed: int, context: dict[str, Any] | None = None) -> None:
        self._init_quote_state()
        self._sigma = 0.0005
        self._last_mid = None
        self._last_mid_t = None
        if context and "max_abs_inventory_lots" in context:
            self.max_abs_inventory_lots = int(context["max_abs_inventory_lots"])

    def on_order_ack(self, ack: OrderAck) -> None:
        self._handle_ack_base(ack)

    def on_fill(self, fill: FillEvent) -> list[AgentAction]:
        self._handle_fill_base(fill)
        return []

    def on_trade(self, trade: TradeEvent) -> list[AgentAction]:
        return []

    def on_timer(self, timestamp: float) -> list[AgentAction]:
        if self._last_snapshot is None:
            return []
        return self._quote(self._last_snapshot)

    def on_book_update(self, snapshot: BookSnapshot) -> list[AgentAction]:
        self._last_snapshot = snapshot
        if snapshot.mid_price is not None:
            if self._last_mid is not None and self._last_mid_t is not None:
                dt = snapshot.timestamp - self._last_mid_t
                if dt > 1e-4 and self._last_mid > 0:
                    ret = math.log(snapshot.mid_price / self._last_mid)
                    inst_vol = abs(ret) / math.sqrt(dt)
                    self._sigma = 0.94 * self._sigma + 0.06 * min(0.01, inst_vol)
            self._last_mid = snapshot.mid_price
            self._last_mid_t = snapshot.timestamp
        return self._quote(snapshot)

    def _quote(self, snap: BookSnapshot) -> list[AgentAction]:
        if not snap.is_two_sided or snap.mid_price is None:
            return self._pull_all("missing_two_sided")

        mid = snap.mid_price
        # Convert relative sigma to dollar price std: sigma_dollar = mid * sigma
        sigma_d = mid * max(1e-5, self._sigma)
        var_tau = (sigma_d * sigma_d) * self.tau_sec
        res_price = mid - self._inventory_lots * self.gamma * var_tau
        half_spread_d = 0.5 * (
            self.gamma * var_tau + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        )

        half_ticks = max(1, min(15, int(round(half_spread_d / snap.tick_size))))
        res_ticks = res_price / snap.tick_size
        bid_px = max(1, int(math.floor(res_ticks - half_ticks)))
        ask_px = max(bid_px + 2, int(math.ceil(res_ticks + half_ticks)))

        bid_qty = self.order_size_lots if self._inventory_lots < self.max_abs_inventory_lots else 0
        ask_qty = self.order_size_lots if self._inventory_lots > -self.max_abs_inventory_lots else 0
        return self._sync_quotes(bid_px, bid_qty, ask_px, ask_qty, reprice_threshold_ticks=1)
