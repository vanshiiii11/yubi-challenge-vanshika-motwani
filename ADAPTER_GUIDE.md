# External Tournament Adapter Guide

`src/interface/adapter.py` decouples the `AdaptiveASAgent` strategy and `RiskManager` gateway from any specific venue or tournament protocol. Both **event-driven** callbacks and **poll-style** `step(book_snapshot) -> orders` loops are supported without changing strategy or risk code.

## The 4 Functions to Implement

Subclass `ExternalTournamentAdapter` (`src/interface/adapter.py`) and implement these four methods for your tournament harness:

1. **Book/Trade Callbacks (`decode_book_message`, `decode_trade_message`)**
   - `decode_book_message(raw_msg) -> BookSnapshot`: Convert venue L2/L3 prices to integer ticks (`int(round(price / self.tick_size))`) and sizes to integer lots.
   - `decode_trade_message(raw_msg) -> TradeEvent`: Map public trade price, lot size, and aggressor `Side`.
2. **Fill Callback (`decode_fill_message`)**
   - `decode_fill_message(raw_msg) -> FillEvent`: Map private execution reports into `FillEvent` and update `self.account` (`cash`, `inventory_lots`, `open_orders`, `pending_orders`).
3. **Order Submit & Cancel (`encode_action` + `send_fn`)**
   - `encode_action(action) -> Any`: Serialize `OrderIntent` (new limit/market order), `CancelIntent`, and `CancelAllIntent` into the venue's wire payload. Pass your venue's transport function as `send_fn` when instantiating the adapter.

## Event-Driven vs Poll-Style Usage

- **Event-driven**: Forward incoming venue messages to `adapter.on_raw_book(msg)`, `adapter.on_raw_trade(msg)`, `adapter.on_raw_fill(msg)`, and `adapter.on_raw_timer(ts)`. Risk-filtered actions are automatically passed to `send_fn(encode_action(action))`.
- **Poll-style**: Call `actions = adapter.step(book_snapshot)` directly (no `send_fn` required) to receive risk-filtered `list[AgentAction]` synchronously.

## Config-Driven Venue Parameters

Pass `tick_size`, `lot_size`, `maker_fee_bps`, `taker_fee_bps`, `agent_latency_sec`, `feed_latency_sec`, and `max_abs_inventory_lots` via `agent.reset(seed, context=...)` and `SimConfig` / `RiskConfig` — no venue constants are hardcoded in the agent.
