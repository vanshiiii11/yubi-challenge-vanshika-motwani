# Implementation Plan — Adversarial Market-Making Agent

## Milestones

| Phase | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| M1 | Project scaffold & environment | `PLAN.md`, `AI_BUGS.md`, `requirements.txt`, Python 3.12 venv | Done |
| M2 | Interface contracts & Simulator | `src/interface/`, `src/sim/` (LOB, fair value, background/toxic traders, latency), unit + invariant tests | Done |
| M3 | Hard Risk Layer | `src/risk/` (position, notional, size, open orders, rate limit, drawdown kill switch, price band), tests | Done |
| M4 | Baseline & Opponent Agents | `src/agent/baselines.py` (Naive, InvSkew, AggressiveUndercutter, LegacyV1) | Done |
| M5 | Adaptive A-S + Toxicity + Regime | `src/agent/estimators.py`, `src/agent/avellaneda_stoikov.py`, anti-gaming & markout feedback | Done |
| M6 | Evaluation, Tournament & Tuning | `src/eval/`, `src/tune/` (`TRAIN`/`VAL`, `DEV` 3000..3054 validation-grade, `FRESH_TEST` 4000..4054), ablations, stress tests, benchmarks | Done |
| M7 | Packaging & Verification | `Dockerfile`, `Makefile`, `make run` (<3 min), clean-clone Docker build (`--no-cache`) | Done |
| M8 | Final Documentation | `README.md`, `SUBMISSION.md` (<=800 words), `DEFENSE_NOTES.md`, final `AI_BUGS.md` | Done |

## Module List (`src/`)

- `src/interface/`:
  - `types.py`: Immutable dataclasses (`BookSnapshot`, `TradeEvent`, `FillEvent`, `OrderAck`, `OrderIntent`, `CancelIntent`, `CancelAllIntent`, `RiskViolation`) and integer tick/lot helpers.
  - `agent.py`: Abstract `MarketMakerAgent` base class (`on_book_update`, `on_trade`, `on_fill`, `on_timer`).
  - `adapter.py`: `SimulatorAdapter` (enforces `RiskManager` gateway) and documented `ExternalTournamentAdapter` template.
- `src/sim/`:
  - `config.py`: Pydantic configuration models (`SimConfig`, `RegimeParams`, `TraderMixConfig`, `FeeConfig`).
  - `order_book.py`: Price-time priority limit order book using integer ticks/lots, self-trade prevention, partial fills, maker/taker fees.
  - `fair_value.py`: Regime-switching (`calm`/`volatile`/`crisis`) GBM + Poisson jump latent fair-value generator.
  - `traders.py`: `NoiseTrader`, `InformedTrader`, `MomentumTrader`, `ToxicFlowGenerator` (sweeps, quote-stuffing, one-sided runs), and passive liquidity anchor.
  - `latency.py`: Deterministic min-heap event queue with configurable feed and agent-to-exchange latencies.
  - `engine.py`: Deterministic event-driven `ExchangeSimulator` supporting single-agent and multi-agent tournament runs.
- `src/risk/`:
  - `config.py`: Pydantic `RiskConfig`.
  - `manager.py`: Non-bypassable `RiskManager` enforcing inventory, notional, order size, open orders, sliding-window message rate, price bands, and drawdown kill-switch flattening.
- `src/agent/`:
  - `config.py`: Pydantic `AgentConfig`.
  - `baselines.py`: `NaiveFixedSpreadAgent`, `InventorySkewAgent`, `AggressiveUndercutterAgent`, `LegacyV1Agent`.
  - `estimators.py`: Online EWMA volatility, arrival intensity (`kappa`), regime detector, VPIN/OFI/autocorrelation toxicity monitor, and post-fill markout feedback.
  - `avellaneda_stoikov.py`: `AdaptiveASAgent` implementing A-S reservation price & spread, asymmetric toxicity skew, regime scaling, anti-flicker hysteresis, and post-jump cooldown.
- `src/eval/`:
  - `metrics.py`: PnL, Sharpe, Sortino, Max Drawdown, fill rate, inventory stats, spread captured, adverse selection cost, PnL decomposition.
  - `runner.py`: Backtest, ablation, stress-suite, regime breakdown, head-to-head/round-robin tournament, latency & throughput benchmarks, CLI report formatting.
- `src/tune/`:
  - `search.py`: Reproducible random/guided search on TRAIN seeds (`1000-1029`), selection on VALIDATION seeds (`2000-2019`), saving best config to `configs/tuned_agent.json`.
- `src/cli.py`: Unified entrypoint for `make run`, `make full`, `tune`, and sample data generation.

## Key Risks & Mitigations

1. **Overfitting to specific seeds**: Strictly isolate `TRAIN` (`1000..1029`), `VALIDATION` (`2000..2019`), and `TEST` (`3000..3049+`) seed ranges; report held-out test metrics once after tuning is frozen, plus modified-parameter stress tests.
2. **`make run` exceeding 3-minute budget**: Keep dependencies minimal (no heavy compilation in Docker), benchmark simulator throughput early, and calibrate `configs/eval_fast.json` so Docker build + pytest + sample backtest + tournament + held-out eval completes comfortably under 120 seconds.
3. **Accounting / Inventory leaks across partial fills & cancels**: Represent all prices in integer ticks and quantities in integer lots; account for worst-case open resting exposure in `RiskManager`; prove conservation and reconciliation invariants with `hypothesis`.
4. **Unrealistic simulator dynamics (trivial spreads or infinite profits)**: Ensure background liquidity anchor + competing market makers + informed traders with future-fair-value visibility create real adverse selection and queue competition.
