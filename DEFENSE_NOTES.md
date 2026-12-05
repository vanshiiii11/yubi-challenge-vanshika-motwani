# Defense Notes — Adversarial Market-Making Agent

Plain-English engineering rationale, mathematical definitions, risk controls, and 15 hard interview Q&As.

---

## 1. Plain-English Design Choices & Math

- **Integer Ticks & Lots in the Order Book**: Floating-point prices (`100.01 + 0.01`) drift due to IEEE-754 representation (`100.02000000000001`), breaking price-level dictionary lookups and conservation checks. Representing prices as `price_ticks: int` and quantities as `qty_lots: int` guarantees exact FIFO matching, exact quantity conservation, and exact cash/PnL reconciliation (`cash + inventory * lot_size * mark == PnL`).
- **Avellaneda-Stoikov Reservation Price & Spread**:
  - Reservation price: $r = m - q \cdot \gamma_{\text{eff}} \cdot \sigma_{\text{eff}}^2 \cdot \tau$. When long ($q > 0$), $r < m$, lowering both bid and ask so sells fill faster and buys fill slower. We bound $|r - m| \le \text{half\_spread}$ under normal inventory ($|q| < 0.75 Q_{\max}$) so regime-scaled $\gamma$ never pushes our passive ask below $m$ into informed buyers.
  - Optimal spread: $\delta = \gamma_{\text{eff}} \sigma_{\text{eff}}^2 \tau + \frac{2}{\gamma_{\text{eff}}} \ln(1 + \gamma_{\text{eff}} / \kappa)$. Here $\kappa$ is strictly in $\text{dollar}^{-1}$ (matching $\sigma_d = m \cdot \sigma_{\text{eff}}$), bounded in $[150, 500]\,\text{dollar}^{-1}$ so fill-depth feedback never spirals quotes off-market.
- **Volatility & Jump Guard**: Sub-50ms mid-price updates suffer discrete 1-tick bid-ask bounce that inflates `|ret|/sqrt(dt)` by 4–10x. We sample diffusion EWMA on a `0.40s` macro grid while checking every tick (`dt_inst = max(0.05, dt)` and move `> 6 bps`) for sudden jumps. Jumps trigger an immediate `CancelAllIntent` cooldown (`jump_cooldown_sec`) and add decaying `jump_intensity` spread padding on re-entry.
- **Toxicity Monitor**: Combines normalized Order Flow Imbalance (OFI), equal-volume bucket VPIN (`18`-lot buckets, `12`-bucket window), lag-1 trade-sign autocorrelation, and time-decaying (`8s` half-life) `1.5s` post-fill markout. A deadzone (`tox <= 0.22`) keeps quotes competitive in calm noise; above that, spreads widen multiplicatively, the exposed side skews/pulls directionally, and extreme undirected toxicity (`>= 0.81..0.93`) pulls all quotes.

## 2. Hard Risk Limits (`src/risk/manager.py`)

Every outgoing `AgentAction` passes through `RiskManager.evaluate_actions` inside `SimulatorAdapter` (and `ExternalTournamentAdapter`):
1. `max_abs_inventory_lots` (`20`): Checks `current_inv + resting_open + in_flight_pending + new_qty`. Clips or rejects before submission, making breaches mathematically impossible even under latency.
2. `max_notional` (`3000.0`): Caps worst-case position value using latest mid/last mark.
3. `max_order_size_lots` (`5`): Clips single orders above cap.
4. `max_open_orders` (`8`): Counts resting + pending GTC orders to prevent orphan order accumulation.
5. `max_message_rate_per_sec` (`40`): Sliding 1.0s window reserving 2 emergency slots for kill-switch `CancelAll` + flatten.
6. `price_band_bps` (`150 bps`) & `crossed_quote_guard`: Rejects fat-finger prices and intra-batch `bid >= ask`.
7. `max_drawdown` (`60.0`) Kill Switch: Tracks `peak_equity - current_equity`. On breach, permanently blocks new strategy orders, cancels all open orders, and emits `MARKET` flatten chunks until `inventory == 0`.

---

## 3. 15 Hard Interview Questions & Concise Answers

1. **What would you change if latency doubled (e.g., 10ms -> 20ms order, 5ms -> 10ms feed)?**  
   Increase `min_half_spread_ticks` / `tox_spread_mult` because the sniping window doubles, widen `jump_cooldown_sec` and `markout_horizon_sec`, lower `reprice_threshold_ticks` sensitivity (or skew earlier on OFI/VPIN before price moves), and tighten `base_order_size_lots` so stale quotes expose smaller size.
2. **What would you change if the inventory limit halved (20 -> 10 lots)?**  
   Double `gamma_base` (or scale `gamma` inversely with `max_abs_inventory`), lower `base_order_size_lots` from `2–3` to `1–2`, tighten `inventory_size_decay`, and increase `effective_tau_sec` so reservation skew aggressively mean-reverts inventory well before hitting the `10`-lot cap.
3. **What would you change if informed traders doubled?**  
   Raise `tox_spread_mult` and `as_feedback_gain`, lower `tox_pull_threshold` (`0.81 -> 0.72`), raise `spread_floor_volatile_ticks` to `3`, and rely more heavily on asymmetric directional pulling (`pull_ask` / `pull_bid`) rather than staying two-sided when `|dir_tox|` spikes.
4. **Why did `Adaptive A-S` finish 4th on raw PnL in the 20-seed fresh shared-book tournament (`-0.90`) despite winning the 55-seed single-agent ablation (`Sharpe 0.77`, `MaxDD 3.63`)?**  
   In a shared book with `AggressiveUndercutter` (which pennies inside BBO), `Adaptive A-S`'s 2-tick calm floor and wider volatile/toxic spreads sit behind `AggressiveUndercutter`, losing benign small noise fills while catching tail sweeps. `Adaptive A-S` still had the lowest `MaxDD` (`4.06`) and lowest `PnL std` (`2.74`) in the tournament. A 1-tick calm experiment on `4000..4019` lost PnL (`-1.92 ± 4.56`) because 1-tick quotes earn ~1 tick per fill against informed flow moving 2–4 ticks.
5. **Why does your `Naive Fixed Spread` (`±2` ticks) beat `Naive(1t)` in your simulator?**  
   Because `AnchorLiquidityProvider` sits at `±3` ticks, quoting `±2` ticks still captures front-of-queue noise fills while earning double the spread (`2` ticks vs `1` tick) to offset `0.9s`-horizon informed flow.
6. **How do you prevent overfitting when tuning parameters?**  
   Disjoint seed partitions: `TRAIN (1000..1019)` for candidate search, `VAL (2000..2014)` for selection, `DEV (3000..3054)` used during development (validation-grade), and `FRESH_TEST (4000..4054)` as the clean test range, plus modified-parameter stress tests (`2.2x` vol, `2.5x` informed, `40ms` latency).
7. **Why did you remove the 40ms/80ms re-quote time throttle?**  
   Ablations proved that blocking routine updates for `40–80ms` after quoting kept resting quotes stale during mid moves, doubling adverse selection (`7.16 -> 15.99`). Replacing it with a sliding-window message budget (`34/sec` vs `40/sec` hard cap) eliminates rate-limit rejections with zero delay in normal markets.
8. **How does `RiskManager` prevent inventory limit breaches when orders are in flight?**  
   `RiskManager` tracks `pending_orders` immediately upon approval and evaluates `inventory_lots + open_orders + pending_orders + new_qty`. Even if all resting and in-flight orders fill simultaneously during latency, position cannot exceed `max_abs_inventory_lots`.
9. **What happens if `RiskManager` rejects a `CancelIntent`?**  
   We discovered this exact bug (`Bug 12`): if `_sync_side` clears `_active_bid` before `RiskManager` rejects the cancel, the order becomes an untracked orphan. `SimulatorAdapter` now fires `on_cancel_rejected` and `_QuoteManagerMixin` maintains an `_orphan_cancels` retry queue.
10. **Why did you use VPIN alongside OFI and markout?**  
    OFI detects book-pressure shifts immediately before trades print; VPIN + trade-sign autocorrelation detect sustained toxic volume runs even when top-of-book depth is rapidly replenished; markout measures actual realized adverse selection (`P(fill+h) - P(fill)`) to adapt if an undetected toxic pattern slips through.
11. **Why add wall-clock decay to `adverse_selection_ticks`?**  
    Without decay (`Bug 10`), a single bad toxic fill widened spreads behind `Anchor`, cutting fills to zero and freezing `ewma_markout_ticks` permanently. An `8s` exponential decay lets the agent re-enter once toxic flow subsides.
12. **How do you prevent self-trading?**  
    `LimitOrderBook` enforces `stp_mode` (`cancel_newest` by default, or `cancel_oldest`) at match time, plus `post_only=True` on passive MM quotes and `crossed_quote_guard` in `RiskManager`.
13. **Why does `ExternalTournamentAdapter` not implement WebSocket/FIX directly?**  
    The prompt specifies the tournament API is unknown and explicitly instructs not to guess a protocol. Isolating `decode_book_message`, `decode_trade_message`, `decode_fill_message`, and `encode_action` ensures zero strategy or risk changes when plugging in the real venue SDK.
14. **How does your simulator ensure zero lookahead leakage?**  
    `FairValueProcess` pre-computes `V(t)` solely from an isolated `SeedSequence`; only `InformedTrader` and `Anchor` read `V(t+h)`/`V(t)`. `FillEvent.fair_at_fill` is explicitly `None` when delivered to agents, and `BookSnapshot`/`TradeEvent` arrive after `feed_latency_sec`.
15. **What is the biggest remaining weakness of the current agent?**  
    In extreme `Crisis` (`15` seeds, `vol = 0.0015/sqrt(s)`), `Adaptive A-S` still loses `-9.61` (`AdvSel = 29.21`) because jumping from `Calm` to `Crisis` has a detection lag over the `0.40s` vol window and `3` ticks inside `Anchor` is still hit during regime transitions. An explicit online HMM changepoint detector or immediate `CRISIS` full-pull trigger when `sigma_fast > 2.5 * sigma_slow` would cut crisis bleed further.
