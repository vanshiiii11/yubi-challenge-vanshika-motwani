"""Hard, non-bypassable risk layer sitting between strategy and order gateway."""

from __future__ import annotations

from collections import deque

from src.interface.types import (
    AgentAccountState,
    AgentAction,
    BookSnapshot,
    CancelAllIntent,
    CancelIntent,
    OrderIntent,
    OrderType,
    RiskViolation,
    Side,
    TimeInForce,
)
from src.risk.config import RiskConfig


class RiskManager:
    """Validates, clips, rejects, and logs every outgoing action from an agent."""

    def __init__(self, config: RiskConfig, initial_ref_price: float = 100.0) -> None:
        self.config = config
        self.initial_ref_price = initial_ref_price
        self.peak_equity: float = 0.0
        self.kill_switch_active: bool = False
        self.kill_switch_time: float | None = None
        self._cancel_all_sent_on_kill: bool = False
        self._msg_timestamps: deque[float] = deque()
        self.violations: list[RiskViolation] = []
        self._internal_seq: int = 0

    def reset(self) -> None:
        """Reset stateful risk counters at episode start."""
        self.peak_equity = 0.0
        self.kill_switch_active = False
        self.kill_switch_time = None
        self._cancel_all_sent_on_kill = False
        self._msg_timestamps.clear()
        self.violations.clear()
        self._internal_seq = 0

    def _prune_rate_window(self, timestamp: float) -> None:
        cutoff = timestamp - 1.0
        while self._msg_timestamps and self._msg_timestamps[0] <= cutoff:
            self._msg_timestamps.popleft()

    def _reserve_emergency_slots(self) -> int:
        # Reserve up to 2 slots in a 1-second window so kill-switch cancel_all + flatten
        # can fire immediately without exceeding max_message_rate_per_sec.
        if self.config.max_message_rate_per_sec >= 6:
            return 2
        if self.config.max_message_rate_per_sec >= 3:
            return 1
        return 0

    def _can_send_strategy_msg(self, timestamp: float) -> bool:
        self._prune_rate_window(timestamp)
        limit = self.config.max_message_rate_per_sec - self._reserve_emergency_slots()
        return len(self._msg_timestamps) < max(1, limit)

    def _can_send_emergency_msg(self, timestamp: float) -> bool:
        self._prune_rate_window(timestamp)
        return len(self._msg_timestamps) < self.config.max_message_rate_per_sec

    def _record_msg(self, timestamp: float) -> None:
        self._msg_timestamps.append(timestamp)

    def _log(
        self,
        timestamp: float,
        rule: str,
        disposition: str,
        detail: str,
        action: AgentAction | str,
    ) -> None:
        self.violations.append(
            RiskViolation(
                timestamp=timestamp,
                rule=rule,
                disposition=disposition,  # type: ignore[arg-type]
                detail=detail,
                original_action=repr(action),
            )
        )

    def _reference_price(self, snapshot: BookSnapshot | None) -> float:
        if snapshot is not None:
            if snapshot.mid_price is not None:
                return snapshot.mid_price
            if snapshot.last_trade_price is not None:
                return snapshot.last_trade_price
            if snapshot.best_bid is not None:
                return snapshot.best_bid
            if snapshot.best_ask is not None:
                return snapshot.best_ask
        return self.initial_ref_price

    def update_drawdown_state(
        self,
        timestamp: float,
        account: AgentAccountState,
        snapshot: BookSnapshot | None,
        lot_size: float,
    ) -> list[AgentAction]:
        """Evaluate mark-to-market equity against ``max_drawdown`` and emit kill actions if breached."""
        ref_px = self._reference_price(snapshot)
        equity = account.mark_to_market(ref_px, lot_size=lot_size)
        if equity > self.peak_equity:
            self.peak_equity = equity

        drawdown = self.peak_equity - equity
        if not self.kill_switch_active and drawdown >= self.config.max_drawdown:
            self.kill_switch_active = True
            self.kill_switch_time = timestamp
            self._log(
                timestamp,
                "max_drawdown",
                "KILL_SWITCH",
                f"Drawdown {drawdown:.4f} >= threshold {self.config.max_drawdown:.4f}",
                "SYSTEM",
            )

        if not self.kill_switch_active:
            return []

        emergency: list[AgentAction] = []
        if not self._cancel_all_sent_on_kill and (account.open_orders or account.pending_orders):
            if self._can_send_emergency_msg(timestamp):
                self._cancel_all_sent_on_kill = True
                self._record_msg(timestamp)
                emergency.append(CancelAllIntent(reason="kill_switch"))

        if self.config.flatten_on_kill_switch and account.inventory_lots != 0:
            # Avoid stacking duplicate flatten orders while one is already in flight,
            # and avoid burning message rate if the target side of the book is empty.
            flatten_side = Side.SELL if account.inventory_lots > 0 else Side.BUY
            has_liquidity = (
                snapshot is None
                or (flatten_side is Side.SELL and snapshot.best_bid_ticks is not None)
                or (flatten_side is Side.BUY and snapshot.best_ask_ticks is not None)
            )
            if has_liquidity and not account.pending_orders and self._can_send_emergency_msg(timestamp):
                qty = min(abs(account.inventory_lots), self.config.max_order_size_lots)
                self._internal_seq += 1
                cid = f"__risk_flatten_{self._internal_seq}"
                account.pending_orders[cid] = (flatten_side, qty)
                self._record_msg(timestamp)
                emergency.append(
                    OrderIntent(
                        client_order_id=cid,
                        side=flatten_side,
                        order_type=OrderType.MARKET,
                        qty_lots=qty,
                        time_in_force=TimeInForce.IOC,
                    )
                )
                self._log(
                    timestamp,
                    "max_drawdown_flatten",
                    "FLATTEN",
                    f"Emitting flatten {flatten_side.value} {qty} lots",
                    cid,
                )
        return emergency

    def evaluate_actions(
        self,
        timestamp: float,
        actions: list[AgentAction],
        account: AgentAccountState,
        snapshot: BookSnapshot | None,
        tick_size: float,
        lot_size: float,
    ) -> list[AgentAction]:
        """Filter, clip, or reject strategy actions through every hard risk limit."""
        approved = self.update_drawdown_state(timestamp, account, snapshot, lot_size)
        if self.kill_switch_active:
            for action in actions:
                if isinstance(action, (CancelIntent, CancelAllIntent)):
                    if self._can_send_emergency_msg(timestamp):
                        self._record_msg(timestamp)
                        approved.append(action)
                    else:
                        self._log(timestamp, "max_message_rate", "REJECTED", "Rate limit during kill", action)
                else:
                    self._log(timestamp, "kill_switch_active", "REJECTED", "Order blocked by kill switch", action)
            return approved

        ref_price = self._reference_price(snapshot)
        band_frac = self.config.price_band_bps * 1e-4
        min_ticks = max(1, int(round(ref_price * (1.0 - band_frac) / tick_size)))
        max_ticks = max(min_ticks, int(round(ref_price * (1.0 + band_frac) / tick_size)))

        # Track intra-batch quotes to forbid submitting bid >= ask in the same batch
        batch_max_bid_ticks: int | None = None
        batch_min_ask_ticks: int | None = None

        # Pre-compute worst-case committed buy/sell exposure including open + pending orders
        open_buy = account.open_buy_lots() + account.pending_buy_lots()
        open_sell = account.open_sell_lots() + account.pending_sell_lots()
        open_count = len(account.open_orders) + len(account.pending_orders)

        for action in actions:
            if isinstance(action, (CancelIntent, CancelAllIntent)):
                if not self._can_send_strategy_msg(timestamp):
                    self._log(timestamp, "max_message_rate", "REJECTED", "Rate limit exceeded", action)
                    continue
                self._record_msg(timestamp)
                approved.append(action)
                continue

            if not isinstance(action, OrderIntent):
                self._log(timestamp, "unknown_action", "REJECTED", "Unsupported action type", action)
                continue

            # 1. Message rate check
            if not self._can_send_strategy_msg(timestamp):
                self._log(timestamp, "max_message_rate", "REJECTED", "Rate limit exceeded", action)
                continue

            # 2. Max open orders check (for GTC limit orders)
            if (
                action.order_type is OrderType.LIMIT
                and action.time_in_force is TimeInForce.GTC
                and open_count >= self.config.max_open_orders
            ):
                self._log(
                    timestamp,
                    "max_open_orders",
                    "REJECTED",
                    f"open_count={open_count} >= {self.config.max_open_orders}",
                    action,
                )
                continue

            # 3. Positive quantity & max order size check (clip)
            if action.qty_lots <= 0:
                self._log(timestamp, "qty_positive", "REJECTED", "Non-positive order qty", action)
                continue

            qty = action.qty_lots
            if qty > self.config.max_order_size_lots:
                self._log(
                    timestamp,
                    "max_order_size",
                    "CLIPPED",
                    f"Clipped qty {qty} -> {self.config.max_order_size_lots}",
                    action,
                )
                qty = self.config.max_order_size_lots

            # 4. Price band & crossing quote guard for limit orders
            px_ticks = action.price_ticks
            if action.order_type is OrderType.LIMIT:
                if px_ticks is None or px_ticks <= 0:
                    self._log(timestamp, "price_band", "REJECTED", "Missing or non-positive price", action)
                    continue
                if px_ticks < min_ticks or px_ticks > max_ticks:
                    self._log(
                        timestamp,
                        "price_band",
                        "REJECTED",
                        f"Price ticks {px_ticks} outside [{min_ticks}, {max_ticks}]",
                        action,
                    )
                    continue
                # Prevent self-crossed quoting within same batch
                if action.side is Side.BUY:
                    if batch_min_ask_ticks is not None and px_ticks >= batch_min_ask_ticks:
                        self._log(
                            timestamp,
                            "crossed_quote_guard",
                            "REJECTED",
                            f"Bid {px_ticks} >= batch ask {batch_min_ask_ticks}",
                            action,
                        )
                        continue
                else:
                    if batch_max_bid_ticks is not None and px_ticks <= batch_max_bid_ticks:
                        self._log(
                            timestamp,
                            "crossed_quote_guard",
                            "REJECTED",
                            f"Ask {px_ticks} <= batch bid {batch_max_bid_ticks}",
                            action,
                        )
                        continue

            # 5. Hard inventory & notional limits (worst-case open + pending + new)
            max_inv = self.config.max_abs_inventory_lots
            notional_max_lots = max(1, int(self.config.max_notional // (max(ref_price, 1e-6) * lot_size)))
            effective_cap = min(max_inv, notional_max_lots)

            if action.side is Side.BUY:
                worst_long = account.inventory_lots + open_buy
                allowed = effective_cap - worst_long
            else:
                worst_short = -account.inventory_lots + open_sell
                allowed = effective_cap - worst_short

            if allowed <= 0:
                rule = "max_abs_inventory" if effective_cap == max_inv else "max_notional"
                self._log(
                    timestamp,
                    rule,
                    "REJECTED",
                    f"No remaining capacity on {action.side.value} (cap={effective_cap})",
                    action,
                )
                continue

            if qty > allowed:
                rule = "max_abs_inventory" if effective_cap == max_inv else "max_notional"
                self._log(
                    timestamp,
                    rule,
                    "CLIPPED",
                    f"Clipped {action.side.value} qty {qty} -> {allowed} (cap={effective_cap})",
                    action,
                )
                qty = allowed

            clipped_action = OrderIntent(
                client_order_id=action.client_order_id,
                side=action.side,
                order_type=action.order_type,
                qty_lots=qty,
                price_ticks=px_ticks,
                time_in_force=action.time_in_force,
                post_only=action.post_only,
            )
            self._record_msg(timestamp)
            account.pending_orders[clipped_action.client_order_id] = (clipped_action.side, qty)
            if clipped_action.side is Side.BUY:
                open_buy += qty
                if px_ticks is not None:
                    batch_max_bid_ticks = px_ticks if batch_max_bid_ticks is None else max(batch_max_bid_ticks, px_ticks)
            else:
                open_sell += qty
                if px_ticks is not None:
                    batch_min_ask_ticks = px_ticks if batch_min_ask_ticks is None else min(batch_min_ask_ticks, px_ticks)

            if clipped_action.order_type is OrderType.LIMIT and clipped_action.time_in_force is TimeInForce.GTC:
                open_count += 1

            approved.append(clipped_action)

        return approved
