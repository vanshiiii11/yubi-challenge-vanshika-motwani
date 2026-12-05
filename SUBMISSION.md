# Submission: Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** `[CANDIDATE_NAME]`  
**Institution & Roll Identifier:** `[INSTITUTION / ROLL_ID]`  
**GitHub Repository Link:** `[GITHUB_REPO_URL]`  
**Target Commit Hash:** `[TARGET_COMMIT_HASH]`

## 1. Problem Definition
Automated market makers earn bid-ask spread from uninformed flow while facing adverse selection from informed traders, toxic sweeps, and inventory risk across shifting volatility regimes. The objective is a deterministic, latency-aware two-sided market-making agent bounded by hard pre-trade risk controls that preserves risk-adjusted returns and low drawdowns out-of-sample.

## 2. Solution Approach with Usecase
**Operator workflow:** (1) Configure venue tick/lot, fees, latency, and risk caps in `configs/`; (2) run `src.cli tune` on isolated `TRAIN` (`1000..1019`) and `VAL` (`2000..2014`) seeds; (3) execute `make run` (Docker build + `pytest` + fast held-out evaluation) or `make full` (`55` held-out `TEST` seeds `3000..3054`); (4) wrap `AdaptiveASAgent` in `ExternalTournamentAdapter` for live tournament play.

**Key trade-offs:** Tight calm quotes (`±1–2` ticks) maximize noise-flow spread capture but suffer sniping during sweeps. We pair a calm-noise deadzone (`tox <= 0.22`) with aggressive widening/skewing during toxicity spikes, accepting fewer fills in crisis regimes (`11.23` vs `18.76` naive spread capture) to cut drawdown (`3.12` vs `10.71`) and adverse selection (`10.39` vs `16.32`).

## 3. User Interface Design
A deterministic CLI (`src.cli`) prints reproducibility metadata (Python, CPU, seed splits, SHA-256 config hash), formatted ASCII leaderboard tables (rank, `PnL Mean±Std`, Sharpe, MaxDD, SpreadCapture, AdverseSelection, InventoryPnL, p99 decision latency), head-to-head pairings, and stress breakdowns, while persisting `reports/*.json` and `data/sample_market_trace.csv`.

## 4. System Architecture & Technical Approach
- **Exchange Simulator (`src/sim/`):** Heap-ordered discrete-event engine (`EventQueue`) modeling feed/order latencies (`5ms`/`10ms±2ms`), integer tick/lot price-time `LimitOrderBook` with self-trade prevention, regime-switching GBM+jump fair value (`calm`/`volatile`/`crisis`), anchor depth (`±3` ticks), Poisson noise, informed traders (`V(t+0.9s)`), momentum traders, and toxic bursts (sweeps, quote stuffing, one-sided runs).
- **Quoting Engine (`src/agent/`):** Avellaneda-Stoikov reservation price $r = m - q\gamma_{\text{eff}}\sigma_{\text{eff}}^2\tau$ (bounded skew) and spread $\delta = \gamma_{\text{eff}}\sigma_{\text{eff}}^2\tau + \frac{2}{\gamma_{\text{eff}}}\ln(1+\gamma_{\text{eff}}/\kappa)$. Volatility uses macro-sampled (`0.4s`) dual-EWMA with winsorization and jump cooldowns; 3-state hysteresis scales $\gamma$ and spread floors by regime.
- **Toxicity & Feedback:** Combines normalized OFI, volume-bucket VPIN, lag-1 trade-sign autocorrelation, and decaying `1.5s` post-fill markout to widen spreads, skew/pull the exposed side, and scale order sizes.

## 5. Invariants, Concurrency & Edge Conditions
`RiskManager` (`src/risk/`) enforces hard caps between strategy and gateway: `max_abs_inventory` (including open + in-flight pending orders), `max_notional`, `max_order_size`, `max_open_orders`, sliding 1s `max_message_rate`, `price_band` / non-crossed guard, and a `max_drawdown` kill-switch that cancels all and flattens to zero. `19` pytest + Hypothesis tests prove book conservation, no double-fills, exact cash/inventory reconciliation, cross-platform determinism, 10-sigma jumps, flash crashes, vanishing liquidity, stale feeds, and STP.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python `3.12.13` (macOS arm64, 10 CPUs) for 55-seed full run (`config_hash=96c32f3dc6ca`); Docker `python:3.12.8-slim` (Linux aarch64) verified bit-identical (`make run` in `2m14s` cold build). **Assumptions:** `tick=0.01`, `lot=1`, maker rebate `-0.2 bps`, taker fee `1.5 bps`, `anchor_half_spread=3` ticks, `max_inv=20`, strictly disjoint `TRAIN(1000..1019)` / `VAL(2000..2014)` / `TEST(3000..3054)`.

- **55-Seed Held-Out Ablation (`TEST=3000..3054`):**
  - `Naive Fixed Spread`: PnL `+1.57±12.84`, Sharpe `0.89`, MaxDD `10.71`, AdvSel `16.32`.
  - `A-S (No Toxicity/Regime)`: PnL `-1.13±7.02`, Sharpe `0.59`, MaxDD `5.95`, AdvSel `15.91`.
  - `Adaptive A-S (Full)`: **PnL `+1.65±3.86` (95% CI `[+0.60, +2.62]`)**, **Sharpe `1.10`**, **MaxDD `3.12`**, **AdvSel `10.39`**.
- **Regimes (15 seeds each):** Calm `+5.31±2.07` (Sharpe `4.27`), Volatile `-1.66±2.16`, Crisis `-9.61±5.61`, Toxic-Heavy `-0.26±2.61`.
- **20-Seed Shared-Book Tournament:** `Adaptive A-S` achieved lowest MaxDD (`3.65`) and lowest PnL std (`3.78`), placing 5th on raw PnL (`-0.99`, Sharpe `0.20`) behind `legacy_v1` (`+2.27`), `aggressive_undercutter` (`+2.13`), `inv_skew` (`+1.87`), and `naive_fixed` (`+0.74`), while beating `legacy_v1` head-to-head (`+2.42` vs `-0.05`).
- **Latency & Throughput:** `55,609 events/sec` single-agent (`33,915` 5-agent tournament); decision latency `p50=10.0µs`, `p95=23.2µs`, `p99=26.9µs`.

## 7. Trade-Off Analysis & Scalability Limits
At 10x throughput (`~550k events/sec`), Python object allocation (`BookSnapshot` tuples), `heapq` scheduling, and O(L) list level deletion become bottlenecks. Remediation: migrate hot matching/estimator loops to Cython/C++ or ring-buffered NumPy structs, emit delta updates rather than full L2 snapshots, and co-locate strategy/risk in one lock-free process.

## 8. AI Assistance Audit Log
**Tools used:** Antigravity AI coding assistant for architecture, implementation, tests, and tuning diagnostics.  
**Real AI-introduced flaws diagnosed and fixed (see `AI_BUGS.md`):**
1. *`kappa` unit mismatch:* Initialized `kappa=1.8` (per-tick) in a dollar-denominated A-S formula, producing a `53.9`-tick half-spread and zero calm fills; fixed to `1/dollar` (`kappa=260.0`).
2. *Orphan-order leak on rejected cancels:* `_sync_side` overwrote `_active_bid` before `RiskManager` evaluated `CancelIntent`; when `max_message_rate` rejected the cancel, `on_cancel_rejected` saw non-None `_active_bid`, leaving 8 orphan orders (`3,105` `max_open_orders` rejections on seed `3000`). Fixed via `_orphan_cancels` retry queue and sliding-window strategy budget.
3. *Markout deadlock:* `ewma_markout_ticks` only updated on matured fills, locking quotes behind Anchor after one bad fill; fixed via exponential wall-clock decay.
