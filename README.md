# Adversarial Market-Making Agent

Production-grade automated two-sided market-making agent, deterministic event-driven limit-order-book exchange simulator, hard non-bypassable risk gateway, and out-of-sample adversarial evaluation suite.

## Run Command

```bash
make run
```

This single command builds the pinned Docker image (`python:3.12.8-slim`), runs the `pytest` + `hypothesis` invariant suite (`27` tests), generates deterministic sample data (`data/sample_market_trace.csv`), runs the fast evaluation on dev seeds (`3000..3009`), ablations, regime breakdown, tournament, and stress suite, and prints the leaderboard table in under 3 minutes.

For the full 55-seed dev-range evaluation (`3000..3054`, validation-grade), run:

```bash
make full
```

For the 55-seed clean fresh test evaluation (`4000..4054`, writing `reports/fresh_eval_report.json`), run:

```bash
make fresh
```

## Architecture Flow

```text
+-----------------------------------------------------------------------+
|                Event-Driven Exchange Simulator (src/sim/)             |
|  - Price-time LimitOrderBook (integer ticks & lots, STP, fees/rebate) |
|  - FairValueProcess (Regime-switching Calm/Volatile/Crisis GBM+Jumps) |
|  - Background Flow (Anchor, Noise, Informed V(t+h), Momentum, Toxic)  |
|  - LatencyModel (feed_latency_sec, agent_latency_sec + jitter)        |
+----------------------------------+------------------------------------+
                                   | BookSnapshot / TradeEvent / FillEvent
                                   v
+----------------------------------+------------------------------------+
|                   Interface & Adapter (src/interface/)                |
|  - MarketMakerAgent ABC (on_book_update, on_trade, on_fill, on_timer) |
|  - SimulatorAdapter / ExternalTournamentAdapter                       |
+----------------------------------+------------------------------------+
                                   |
          +------------------------+------------------------+
          | Raw AgentAction intents                         ^ Rejected/Acked
          v                                                 | feedback
+---------+-------------------------+   +-------------------+-----------+
|  Adaptive A-S Strategy (src/agent)|   |  Hard Risk Gateway (src/risk) |
|  - Online EWMA Vol & Jump Guard   |-->|  - Max Inventory (incl. open) |
|  - Arrival Intensity (kappa)      |   |  - Max Notional & Order Size  |
|  - Regime Detector (Calm/Vol/Cri) |   |  - Max Open Orders & Rate Cap |
|  - Toxicity (VPIN, OFI, AC, Mark) |   |  - Price Band & Crossed Guard |
|  - A-S Reservation & Skew Engine  |   |  - Drawdown Kill-Switch+Flat  |
+-----------------------------------+   +-------------------+-----------+
                                                            | Safe Orders
                                                            v
                                                Exchange Matching Engine
```

## External Tournament Adapter Notes

Because the external tournament wire protocol is unknown ahead of time, `src/interface/adapter.py` isolates all strategy and risk logic behind `MarketMakerAgent` and `ExternalTournamentAdapter`. To connect to an external venue (WebSocket, REST, FIX, or gRPC), subclass `ExternalTournamentAdapter` and implement only four methods:

1. `decode_book_message(raw_msg) -> BookSnapshot` (convert prices to integer ticks `round(price / tick_size)` and sizes to integer lots).
2. `decode_trade_message(raw_msg) -> TradeEvent` (map aggressor side and trade print).
3. `decode_fill_message(raw_msg) -> FillEvent` (reconcile `self.account.cash`, `inventory_lots`, and `open_orders`).
4. `encode_action(action) -> Any` (serialize `OrderIntent`, `CancelIntent`, and `CancelAllIntent` for the venue's order-entry transport).

All outgoing actions remain strictly gated by `RiskManager.evaluate_actions(...)` inside `_dispatch(...)`.

## Repository Layout

- `src/interface/`: Protocol-agnostic `MarketMakerAgent`, immutable event dataclasses, `SimulatorAdapter`, `ExternalTournamentAdapter`.
- `src/sim/`: `LimitOrderBook`, `FairValueProcess`, `BackgroundFlowManager`, `LatencyModel`, `ExchangeSimulator`.
- `src/risk/`: Hard, non-bypassable `RiskManager` and `RiskConfig`.
- `src/agent/`: `AdaptiveASAgent`, online estimators (`OnlineVolatilityEstimator`, `OrderArrivalIntensityEstimator`, `RegimeDetector`, `ToxicityMonitor`), and baseline/opponent bots (`NaiveFixedSpreadAgent`, `InventorySkewAgent`, `AggressiveUndercutterAgent`, `LegacyV1Agent`).
- `src/eval/`: PnL decomposition (`spread_capture`, `adverse_selection_cost`, `inventory_pnl`, `net_fees`), Sharpe/Sortino/MaxDD, tournament & stress runners.
- `src/tune/`: Disjoint-seed hyperparameter search (`TRAIN=1000..1019`, `VAL=2000..2014`; `DEV=3000..3054` validation-grade; `FRESH_TEST=4000..4054` clean test).
- `tests/`: Unit, edge-case, invariant, and `hypothesis` property-based tests.
- `configs/`: Tuned agent (`tuned_agent.json`), simulator (`sim_default.json`), and risk (`risk_default.json`) configs.
- `data/` & `reports/`: Deterministic sample trace (`sample_market_trace.csv`) and evaluation JSON reports (`fast_eval_report.json`, `dev_eval_report.json`, `fresh_eval_report.json`).
