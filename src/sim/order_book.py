"""Deterministic price-time priority limit order book with integer ticks and lots."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from typing import Literal

from src.interface.types import BookLevel, BookSnapshot, OrderType, Side, TimeInForce


@dataclass(slots=True)
class RestingOrder:
    """Single resting limit order stored in a price-level FIFO queue."""

    order_id: int
    trader_id: str
    client_order_id: str
    side: Side
    price_ticks: int
    original_lots: int
    remaining_lots: int
    timestamp: float
    sequence_id: int


@dataclass(frozen=True, slots=True)
class FillRecord:
    """Internal matching-engine fill record produced during matching."""

    timestamp: float
    sequence_id: int
    maker_id: str
    taker_id: str
    maker_order_id: int
    taker_order_id: int
    maker_client_order_id: str
    taker_client_order_id: str
    taker_side: Side
    price_ticks: int
    qty_lots: int
    maker_remaining_lots: int
    taker_remaining_lots: int
    maker_fee: float
    taker_fee: float


@dataclass(frozen=True, slots=True)
class OrderProcessResult:
    """Outcome of submitting a new order to the matching engine."""

    order_id: int
    accepted: bool
    reason: str
    fills: tuple[FillRecord, ...]
    resting_lots: int
    cancelled_lots: int


class LimitOrderBook:
    """Price-time priority limit order book using exact integer ticks and lots."""

    def __init__(
        self,
        tick_size: float = 0.01,
        lot_size: float = 1.0,
        maker_fee_bps: float = -0.2,
        taker_fee_bps: float = 1.5,
        stp_mode: Literal["cancel_newest", "cancel_oldest"] = "cancel_newest",
    ) -> None:
        if tick_size <= 0.0 or lot_size <= 0.0:
            raise ValueError("tick_size and lot_size must be positive")
        self.tick_size = tick_size
        self.lot_size = lot_size
        self.maker_fee_rate = maker_fee_bps * 1e-4
        self.taker_fee_rate = taker_fee_bps * 1e-4
        self.stp_mode = stp_mode

        self._bid_prices: list[int] = []  # sorted ascending; best bid is [-1]
        self._ask_prices: list[int] = []  # sorted ascending; best ask is [0]
        self._bid_levels: dict[int, deque[RestingOrder]] = {}
        self._ask_levels: dict[int, deque[RestingOrder]] = {}
        self._bid_level_qty: dict[int, int] = {}
        self._ask_level_qty: dict[int, int] = {}

        self._orders_by_id: dict[int, RestingOrder] = {}
        self._orders_by_trader: dict[str, set[int]] = {}
        self._next_order_id: int = 1
        self._sequence_id: int = 0
        self.last_trade_price: float | None = None

    def price_to_ticks(self, price: float) -> int:
        """Round a float price to nearest integer tick."""
        return int(round(price / self.tick_size))

    def ticks_to_price(self, price_ticks: int) -> float:
        """Convert integer ticks to rounded float price."""
        return round(price_ticks * self.tick_size, 10)

    def best_bid_ticks(self) -> int | None:
        """Highest resting bid price in ticks, or None if bid side empty."""
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask_ticks(self) -> int | None:
        """Lowest resting ask price in ticks, or None if ask side empty."""
        return self._ask_prices[0] if self._ask_prices else None

    def mid_price(self) -> float | None:
        """Current mid-price if both sides exist, else None."""
        bb = self.best_bid_ticks()
        ba = self.best_ask_ticks()
        if bb is None or ba is None:
            return None
        return 0.5 * (bb + ba) * self.tick_size

    def get_order(self, order_id: int) -> RestingOrder | None:
        """Look up an active resting order by exchange order ID."""
        return self._orders_by_id.get(order_id)

    def trader_order_ids(self, trader_id: str) -> tuple[int, ...]:
        """Return tuple of active order IDs for a trader."""
        ids = self._orders_by_trader.get(trader_id)
        return tuple(ids) if ids else ()

    def submit_order(
        self,
        trader_id: str,
        client_order_id: str,
        side: Side,
        order_type: OrderType,
        qty_lots: int,
        timestamp: float,
        price_ticks: int | None = None,
        time_in_force: TimeInForce = TimeInForce.GTC,
        post_only: bool = False,
    ) -> OrderProcessResult:
        """Validate, match, and optionally rest an incoming order."""
        if qty_lots <= 0:
            return OrderProcessResult(0, False, "non_positive_qty", (), 0, 0)

        if order_type is OrderType.LIMIT:
            if price_ticks is None or price_ticks <= 0:
                return OrderProcessResult(0, False, "invalid_limit_price", (), 0, 0)
            if post_only and self._would_cross(side, price_ticks):
                return OrderProcessResult(0, False, "post_only_would_cross", (), 0, qty_lots)
        else:
            time_in_force = TimeInForce.IOC
            post_only = False

        order_id = self._next_order_id
        self._next_order_id += 1
        self._sequence_id += 1

        remaining = qty_lots
        fills: list[FillRecord] = []
        cancelled_lots = 0

        opp_prices = self._ask_prices if side is Side.BUY else self._bid_prices
        opp_levels = self._ask_levels if side is Side.BUY else self._bid_levels
        opp_qty_map = self._ask_level_qty if side is Side.BUY else self._bid_level_qty

        while remaining > 0 and opp_prices:
            best_opp_ticks = opp_prices[0] if side is Side.BUY else opp_prices[-1]
            if order_type is OrderType.LIMIT:
                assert price_ticks is not None
                if side is Side.BUY and best_opp_ticks > price_ticks:
                    break
                if side is Side.SELL and best_opp_ticks < price_ticks:
                    break

            level_queue = opp_levels[best_opp_ticks]
            stp_abort = False

            while remaining > 0 and level_queue:
                resting = level_queue[0]
                if resting.trader_id == trader_id:
                    if self.stp_mode == "cancel_newest":
                        cancelled_lots += remaining
                        remaining = 0
                        stp_abort = True
                        break
                    # cancel_oldest: remove resting order and continue matching
                    self._remove_resting_from_front(
                        resting, opp_prices, opp_levels, opp_qty_map, best_opp_ticks
                    )
                    continue

                exec_lots = min(remaining, resting.remaining_lots)
                remaining -= exec_lots
                resting.remaining_lots -= exec_lots
                opp_qty_map[best_opp_ticks] -= exec_lots

                notional = exec_lots * self.lot_size * self.ticks_to_price(best_opp_ticks)
                maker_fee = notional * self.maker_fee_rate
                taker_fee = notional * self.taker_fee_rate

                self._sequence_id += 1
                self.last_trade_price = self.ticks_to_price(best_opp_ticks)
                fills.append(
                    FillRecord(
                        timestamp=timestamp,
                        sequence_id=self._sequence_id,
                        maker_id=resting.trader_id,
                        taker_id=trader_id,
                        maker_order_id=resting.order_id,
                        taker_order_id=order_id,
                        maker_client_order_id=resting.client_order_id,
                        taker_client_order_id=client_order_id,
                        taker_side=side,
                        price_ticks=best_opp_ticks,
                        qty_lots=exec_lots,
                        maker_remaining_lots=resting.remaining_lots,
                        taker_remaining_lots=remaining,
                        maker_fee=maker_fee,
                        taker_fee=taker_fee,
                    )
                )

                if resting.remaining_lots == 0:
                    level_queue.popleft()
                    self._unindex_order(resting)

            if not level_queue:
                self._delete_empty_level(best_opp_ticks, opp_prices, opp_levels, opp_qty_map)

            if stp_abort:
                break

        resting_lots = 0
        if remaining > 0:
            if order_type is OrderType.LIMIT and time_in_force is TimeInForce.GTC:
                assert price_ticks is not None
                resting_order = RestingOrder(
                    order_id=order_id,
                    trader_id=trader_id,
                    client_order_id=client_order_id,
                    side=side,
                    price_ticks=price_ticks,
                    original_lots=qty_lots,
                    remaining_lots=remaining,
                    timestamp=timestamp,
                    sequence_id=self._sequence_id,
                )
                self._add_resting_order(resting_order)
                resting_lots = remaining
            else:
                cancelled_lots += remaining

        return OrderProcessResult(
            order_id=order_id,
            accepted=True,
            reason="",
            fills=tuple(fills),
            resting_lots=resting_lots,
            cancelled_lots=cancelled_lots,
        )

    def cancel_order(self, trader_id: str, order_id: int) -> RestingOrder | None:
        """Cancel a resting order if it exists and belongs to ``trader_id``."""
        order = self._orders_by_id.get(order_id)
        if order is None or order.trader_id != trader_id:
            return None

        if order.side is Side.BUY:
            prices, levels, qty_map = self._bid_prices, self._bid_levels, self._bid_level_qty
        else:
            prices, levels, qty_map = self._ask_prices, self._ask_levels, self._ask_level_qty

        queue = levels[order.price_ticks]
        queue.remove(order)
        qty_map[order.price_ticks] -= order.remaining_lots
        if not queue:
            self._delete_empty_level(order.price_ticks, prices, levels, qty_map)

        self._unindex_order(order)
        self._sequence_id += 1
        return order

    def cancel_all(self, trader_id: str) -> list[RestingOrder]:
        """Cancel all active resting orders belonging to ``trader_id``."""
        order_ids = list(self._orders_by_trader.get(trader_id, ()))
        cancelled: list[RestingOrder] = []
        for oid in order_ids:
            res = self.cancel_order(trader_id, oid)
            if res is not None:
                cancelled.append(res)
        return cancelled

    def snapshot(self, timestamp: float, depth: int = 5) -> BookSnapshot:
        """Build an immutable L2 snapshot up to ``depth`` levels per side."""
        bid_levels: list[BookLevel] = []
        for p in reversed(self._bid_prices[-depth:]):
            q = self._bid_levels[p]
            bid_levels.append(
                BookLevel(
                    price_ticks=p,
                    price=self.ticks_to_price(p),
                    qty_lots=self._bid_level_qty[p],
                    order_count=len(q),
                )
            )

        ask_levels: list[BookLevel] = []
        for p in self._ask_prices[:depth]:
            q = self._ask_levels[p]
            ask_levels.append(
                BookLevel(
                    price_ticks=p,
                    price=self.ticks_to_price(p),
                    qty_lots=self._ask_level_qty[p],
                    order_count=len(q),
                )
            )

        bb = self.best_bid_ticks()
        ba = self.best_ask_ticks()
        best_bid = self.ticks_to_price(bb) if bb is not None else None
        best_ask = self.ticks_to_price(ba) if ba is not None else None
        mid = 0.5 * (best_bid + best_ask) if (best_bid is not None and best_ask is not None) else None
        spread_ticks = (ba - bb) if (bb is not None and ba is not None) else None

        return BookSnapshot(
            timestamp=timestamp,
            sequence_id=self._sequence_id,
            tick_size=self.tick_size,
            lot_size=self.lot_size,
            best_bid_ticks=bb,
            best_ask_ticks=ba,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid,
            spread_ticks=spread_ticks,
            bid_levels=tuple(bid_levels),
            ask_levels=tuple(ask_levels),
            last_trade_price=self.last_trade_price,
        )

    def check_invariants(self) -> None:
        """Assert strict structural invariants (for testing and verification)."""
        bb = self.best_bid_ticks()
        ba = self.best_ask_ticks()
        if bb is not None and ba is not None:
            assert bb < ba, f"Crossed book: bid={bb} >= ask={ba}"
        assert self._bid_prices == sorted(self._bid_prices)
        assert self._ask_prices == sorted(self._ask_prices)

        indexed_ids: set[int] = set()
        for side_prices, levels, qty_map in (
            (self._bid_prices, self._bid_levels, self._bid_level_qty),
            (self._ask_prices, self._ask_levels, self._ask_level_qty),
        ):
            assert set(side_prices) == set(levels.keys()) == set(qty_map.keys())
            for p in side_prices:
                q = levels[p]
                assert len(q) > 0
                total = 0
                prev_seq = -1
                for order in q:
                    assert order.remaining_lots > 0
                    assert order.remaining_lots <= order.original_lots
                    assert order.sequence_id >= prev_seq
                    prev_seq = order.sequence_id
                    assert self._orders_by_id.get(order.order_id) is order
                    indexed_ids.add(order.order_id)
                    total += order.remaining_lots
                assert total == qty_map[p]
        assert indexed_ids == set(self._orders_by_id.keys())

    def _would_cross(self, side: Side, price_ticks: int) -> bool:
        if side is Side.BUY:
            ba = self.best_ask_ticks()
            return ba is not None and price_ticks >= ba
        bb = self.best_bid_ticks()
        return bb is not None and price_ticks <= bb

    def _add_resting_order(self, order: RestingOrder) -> None:
        if order.side is Side.BUY:
            prices, levels, qty_map = self._bid_prices, self._bid_levels, self._bid_level_qty
        else:
            prices, levels, qty_map = self._ask_prices, self._ask_levels, self._ask_level_qty

        if order.price_ticks not in levels:
            insort(prices, order.price_ticks)
            levels[order.price_ticks] = deque()
            qty_map[order.price_ticks] = 0

        levels[order.price_ticks].append(order)
        qty_map[order.price_ticks] += order.remaining_lots
        self._orders_by_id[order.order_id] = order
        self._orders_by_trader.setdefault(order.trader_id, set()).add(order.order_id)

    def _remove_resting_from_front(
        self,
        resting: RestingOrder,
        prices: list[int],
        levels: dict[int, deque[RestingOrder]],
        qty_map: dict[int, int],
        price_ticks: int,
    ) -> None:
        levels[price_ticks].popleft()
        qty_map[price_ticks] -= resting.remaining_lots
        self._unindex_order(resting)

    def _delete_empty_level(
        self,
        price_ticks: int,
        prices: list[int],
        levels: dict[int, deque[RestingOrder]],
        qty_map: dict[int, int],
    ) -> None:
        del levels[price_ticks]
        del qty_map[price_ticks]
        idx = bisect_left(prices, price_ticks)
        if idx < len(prices) and prices[idx] == price_ticks:
            prices.pop(idx)

    def _unindex_order(self, order: RestingOrder) -> None:
        self._orders_by_id.pop(order.order_id, None)
        trader_set = self._orders_by_trader.get(order.trader_id)
        if trader_set is not None:
            trader_set.discard(order.order_id)
            if not trader_set:
                del self._orders_by_trader[order.trader_id]
