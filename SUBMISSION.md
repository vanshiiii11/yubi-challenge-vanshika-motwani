# Submission: Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** `Vanshika Motwani`  
**Institution & Roll Identifier:** `Vellore institute of Technology (23BCE10036)`  
**GitHub Repository Link:** `https://github.com/vanshiiii11`  
**Target Commit Hash:** `[TARGET_COMMIT_HASH]`

## 1. Problem Definition
Automated market makers earn bid-ask spread from uninformed flow while facing adverse selection from informed traders, toxic sweeps, and inventory risk across shifting volatility regimes. The objective is a deterministic, latency-aware two-sided market-making agent bounded by hard pre-trade risk controls that preserves risk-adjusted returns and low drawdowns out-of-sample.

## 2. Solution Approach with Usecase
**Operator workflow:** (1) Configure venue tick/lot, fees, latency, and risk caps in `configs/`; (2) run `src.cli tune` on `TRAIN` (`1000..1019`) and `VAL` (`2000..2014`) seeds; (3) execute `make run` (Docker build + `pytest` + fast dev eval) or `make fresh` (`4000..4054`); (4) wrap `AdaptiveASAgent` in `ExternalTournamentAdapter` (see `ADAPTER_GUIDE.md`).

**Key trade-offs:** Tighter quotes maximize noise-flow spread capture but suffer sniping during sweeps. We use a 2-tick calm floor (`min_half_spread_ticks=2`, `spread_floor_calm_ticks=2`) with a calm-noise deadzone (`tox <= 0.22`) and toxicity widening, accepting fewer fills (`11.22` vs `17.51` naive spread capture) to cut drawdown (`3.63` vs `11.28`) and adverse selection (`10.84` vs `14.67`).

## 3. User Interface Design
A deterministic CLI (`src.cli`) prints reproducibility metadata (Python, CPU, seed splits, SHA-256 config hash), formatted ASCII leaderboard tables (rank, `PnL Mean±Std`, Sharpe, MaxDD, SpreadCapture, AdverseSelection, InventoryPnL, p99 decision latency), head-to-head pairings, and stress breakdowns, while persisting `reports/*.json` and `data/sample_market_trace.csv`.

## 4. System Architecture & Technical Approach
- **Exchange Simulator (`src/sim/`):** Heap-ordered discrete-event engine (`EventQueue`) modeling feed/order latencies (`5ms`/`10ms±2ms`), integer tick/lot price-time `LimitOrderBook` with self-trade prevention, regime-switching GBM+jump fair value (`calm`/`volatile`/`crisis`), anchor depth (`±3` ticks), Poisson noise, informed traders (`V(t+0.9s)`), momentum traders, and toxic bursts (sweeps, quote stuffing, one-sided runs).
- **Quoting Engine (`src/agent/`):** Avellaneda-Stoikov reservation price $r = m - q\gamma_{\text{eff}}\sigma_{\text{eff}}^2\tau$ (bounded skew) and spread $\delta = \gamma_{\text{eff}}\sigma_{\text{eff}}^2\tau + \frac{2}{\gamma_{\text{eff}}}\ln(1+\gamma_{\text{eff}}/\kappa)$. Volatility uses macro-sampled (`0.4s`) dual-EWMA with winsorization and jump cooldowns; 3-state hysteresis scales $\gamma$ and spread floors by regime.
- **Toxicity & Feedback:** Combines normalized OFI, volume-bucket VPIN, lag-1 trade-sign autocorrelation, and decaying `1.5s` post-fill markout to widen spreads, skew/pull the exposed side, and scale order sizes.

## 5. Invariants, Concurrency & Edge Conditions
`RiskManager` (`src/risk/`) enforces hard caps between strategy and gateway: `max_abs_inventory` (including open + in-flight pending orders), `max_notional`, `max_order_size`, `max_open_orders`, sliding 1s `max_message_rate`, `price_band` / non-crossed guard, and a `max_drawdown` kill-switch that cancels all and flattens to zero. `27` pytest + Hypothesis tests prove book conservation, no double-fills, exact cash/inventory reconciliation, cross-platform determinism, 10-sigma jumps, flash crashes, vanishing liquidity, stale feeds, malformed inputs, and STP.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Docker `python:3.12.8-slim` (Linux aarch64, 10 CPUs, `config_hash=96c32f3dc6ca`). **Data hygiene:** `TRAIN(1000..1019)` and `VAL(2000..2014)` were used for tuning; seeds `3000..3054` were used during development and are therefore validation-grade, not clean test data. All metrics below come from `make fresh` on clean seeds **`4000..4054`** (`tick=0.01`, `lot=1`, maker `-0.2 bps`, taker `1.5 bps`, `max_inv=20`).

- **55-Seed Fresh Ablation (`4000..4054`):**
  - `Naive Fixed Spread`: PnL `+1.16±11.09`, Sharpe `0.69`, MaxDD `11.28`, AdvSel `14.67`.
  - `A-S (No Toxicity/Regime)`: PnL `-0.71±5.60`, Sharpe `0.47`, MaxDD `5.78`, AdvSel `15.67`.
  - `Adaptive A-S (Full)`: PnL `+0.97±3.34` (95% CI `[+0.11, +1.81]`), Sharpe `0.77`, MaxDD `3.63`, AdvSel `10.84`.
- **Regimes (15 fresh seeds each):** Calm `+4.67±2.73` (Sharpe `3.74`), Volatile `-2.27±3.87`, Crisis `-4.62±5.74`, Toxic-Heavy `-2.24±2.18`.
- **20-Seed Fresh Shared-Book Tournament (`4000..4019`):** `Adaptive A-S` ranked 4th of 5 on raw PnL (`-0.90`, Sharpe `0.04`, MaxDD `4.06`) behind `aggressive_undercutter` (`+1.02`), `inv_skew` (`+0.65`), and `legacy_v1` (`-0.42`), ahead of `naive_fixed` (`-1.39`), while beating `legacy_v1` (`+1.83` vs `-1.97`) and `inv_skew` (`+0.89` vs `-4.21`) head-to-head.
- **Latency & Throughput:** `52,166 events/sec` single-agent (`33,489` 5-agent tournament); decision latency `p50=10.5µs`, `p95=24.2µs`, `p99=29.2µs`.

## 7. Trade-Off Analysis & Scalability Limits
The agent's edge is drawdown and adverse-selection control, not guaranteed profit; the 55-seed PnL 95% CI sits close to zero (`[+0.11, +1.81]`), and a 1-tick aggressive calm experiment on `4000..4019` failed (`-1.92±4.56`) because 1-tick quotes earn ~1 tick per fill against informed flow moving 2–4 ticks. Both simulator and agent were written with AI assistance, informed traders peek a fixed `0.9s` ahead, and the real tournament API/ranking rule were unavailable (`ExternalTournamentAdapter` is designed to be swapped). At 10x throughput, Python object allocation and `heapq` become bottlenecks, remediable via Cython/C++ matching and delta snapshots.

## 8. AI Assistance Audit Log
**Tools used:** Antigravity AI assistant for architecture, implementation, tests, and diagnostics.  
**Real AI-introduced flaws diagnosed and fixed (`AI_BUGS.md`):**
1. *`kappa` unit mismatch:* `kappa=1.8` (per-tick) in a dollar-denominated A-S formula caused a `53.9`-tick half-spread and zero calm fills; fixed to `1/dollar` (`kappa=260.0`).
2. *Orphan-order leak on rejected cancels:* `_sync_side` overwrote `_active_bid` before `RiskManager` evaluated `CancelIntent`; when rate-limited, `on_cancel_rejected` saw non-None `_active_bid`, leaving 8 orphan orders (`3,105` `max_open_orders` rejections on seed `3000`). Fixed via `_orphan_cancels` retry queue and sliding-window budget.
3. *Markout deadlock:* `ewma_markout_ticks` only updated on matured fills, locking quotes behind Anchor after one bad fill; fixed via exponential wall-clock decay.
