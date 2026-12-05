# AI Bugs & Engineering Diagnostics Log

Running log of real bugs, subtle design assumptions, and failures encountered and resolved during development.

---

### Bug 1: Missing `cash` update in Hypothesis RiskManager test triggered unexpected kill-switch market flatten
- **What**: Hypothesis property-based test `test_hypothesis_rate_size_and_inventory_limits_never_violated` failed on `price_ticks` range assertion.
- **Symptom**: `AssertionError: assert 9800 <= ((None or 0))` on `OrderIntent(client_order_id='__risk_flatten_1', order_type=OrderType.MARKET, price_ticks=None)`.
- **Diagnosis**: The test simulated random fills by incrementing `acct.inventory_lots` without debiting/crediting `acct.cash`. As a result, `mark_to_market` equity swung artificially, breaching `max_drawdown` and triggering `RiskManager`'s emergency flatten `MARKET` order (which legitimately has `price_ticks=None`).
- **Fix**: Updated the test harness fill simulation to update `acct.cash` consistently with `acct.inventory_lots`, and restricted the price-band assertion to `OrderType.LIMIT` orders.

### Bug 2: Strategy quote-tracking desync when `RiskManager` rejects an `OrderIntent`
- **What**: `_QuoteManagerMixin` optimistically stored `_active_bid` / `_active_ask` on order emission before `RiskManager` filtered outgoing actions.
- **Symptom**: If `RiskManager` rejected a new order (e.g., because an in-flight cancel hadn't freed inventory capacity yet), the exchange never received the order and therefore never sent an `OrderAck(accepted=False)`. The strategy could believe a ghost quote remained active on that side and skip re-quoting.
- **Fix**: Updated `SimulatorAdapter._filter` to emit a local `OrderAck(accepted=False, reason="risk_rejected")` back to the agent whenever `RiskManager` drops an `OrderIntent`, and updated `_QuoteManagerMixin._handle_ack_base` to synchronize clipped `qty_lots` on accepted acks.

### Bug 3: `composite_toxicity` upper bound prevented trade-driven quote pulls when OFI was zero
- **What**: `ToxicityMonitor.composite_toxicity()` used weights `0.40 * vpin_excess + 0.30 * |OFI| + 0.30 * autocorr` against `tox_pull_threshold = 0.82`.
- **Symptom**: `test_one_sided_toxic_flow_run_widens_and_pulls` failed: during a 100% one-sided aggressive buy run between book updates (`|OFI| == 0`), `tox` saturated at `0.70 < 0.82` and never triggered `toxicity_pull_on_trade`.
- **Fix**: Reweighted `composite_toxicity()` to `0.45 * vpin_excess + 0.25 * |OFI| + 0.40 * autocorr` (clamped to `[0, 1]`), allowing simultaneous extreme VPIN + trade-sign autocorrelation (`0.85 >= 0.82`) to trigger quote protection immediately on `on_trade`.

### Bug 4: Avellaneda-Stoikov `kappa` unit mismatch (per-tick vs per-dollar) caused 54-tick spread explosion
- **What**: `AgentConfig.kappa_default` was set to `1.8` (per-tick scale), while `AdaptiveASAgent` evaluated `(2 / gamma) * ln(1 + gamma / kappa)` in dollar units (`sigma_d = mid * sigma`).
- **Symptom**: In the first `fast` evaluation run, `delta_as` evaluated to `$1.08` (`53.9` ticks half-spread), clamping at `max_half_spread_ticks = 25` behind the 3-tick anchor liquidity and yielding `0.00` fills in calm markets.
- **Fix**: Standardized `kappa` strictly in `1 / dollar` units (`kappa_default=180.0`, `kappa_min=40.0`, `kappa_max=400.0`) matching `OrderArrivalIntensityEstimator` (`1 / avg_depth_dollar`) and calibrated `gamma_base=0.55`, `effective_tau_sec=6.0`.

### Bug 5: Sub-50ms bid-ask bounce inflated EWMA volatility and locked `RegimeDetector` in `CRISIS`
- **What**: `OnlineVolatilityEstimator.update` computed `abs(log_ret) / sqrt(dt)` on every book snapshot (`dt >= 0.005s`).
- **Symptom**: Discrete 1-tick mid-price oscillations over `10ms` produced `inst_vol ≈ 0.0020`, pushing `sigma_eff` to `0.00096` and locking `RegimeDetector` into `Regime.CRISIS` even on calm seeds.
- **Fix**: Separated instantaneous jump detection (with `dt_inst = max(0.05, dt)` and minimum `6 bps` move filter) from EWMA diffusion estimation sampled on a `vol_sample_interval_sec = 0.40s` macro grid.

### Bug 6: Blind 40ms re-quote throttle in `AdaptiveASAgent` caused stale-quote sniping
- **What**: `_compute_quotes` returned `[]` unconditionally if `timestamp - _last_quote_time < 40ms` when both quotes were active.
- **Symptom**: Component ablation on `TRAIN` seeds showed `enable_anti_gaming=True` doubled fill volume (`198 -> 537`) and adverse selection (`10.07 -> 18.65`, PnL `-0.83 -> -8.03`) because quotes remained frozen at stale prices for `40ms` after mid moved.
- **Fix**: Removed the blind `40ms` time throttle while retaining `reprice_threshold_ticks` + small-size hysteresis for queue preservation, post-jump cooldowns, and stale-feed pulls.

### Bug 7: Unbounded A-S reservation skew pushed quotes past mid during Crisis/Volatile regimes
- **What**: `res_price = mid - q * gamma * sigma_d^2 * tau` had no skew cap when `gamma` scaled by `2.45x` in `Regime.CRISIS`.
- **Symptom**: Component ablation showed `AS+Reg` increased adverse selection (`4.65 -> 7.31`) and dropped PnL (`+2.71 -> -1.52`) because moderate inventory (`|q| = 5`) pushed one side's quote past `mid` into informed order flow.
- **Fix**: Bounded `|res_price - mid| <= half_spread` for normal inventory (`|q| < 0.75 * max_inv`), preserving skew without crossing mid adversely, while still allowing aggressive liquidation skew near hard inventory limits.

### Bug 8: Post-jump cooldown re-entered with tight spreads into continuation flow
- **What**: After `post_jump_cooldown` expired (`0.29s`), `AdaptiveASAgent` immediately re-quoted at baseline spread right into post-jump momentum/informed waves.
- **Symptom**: `AS+Anti` exhibited higher adverse selection (`8.44` vs `4.65`) on jump-heavy episodes.
- **Fix**: Added decaying `jump_intensity` spread widening (`+1.2 * jump_intensity` ticks) on post-jump re-entry and tightened `jump_cooldown_sec` defaults.

### Bug 9: Outward `floor/ceil` rounding and zero-deadzone toxicity widening caused adverse queue selection
- **What**: `AdaptiveASAgent` applied `1 + tox_spread_mult * tox` with no noise-floor deadzone and used `math.floor`/`math.ceil` when snapping quotes to ticks.
- **Symptom**: Normal calm-market noise (`tox ≈ 0.18`) inflated `half_spread` from `1.05` to `1.34` ticks, and `floor/ceil` snapped quotes to `±2` ticks behind 1-tick competitors (`AggressiveUndercutter`). As a result, `AdaptiveAS` missed benign 1-tick noise fills and mainly absorbed tail sweeps.
- **Fix**: Added a calm-noise deadzone (`tox_excess = max(0, (tox - 0.22) / 0.78)`) and switched tick snapping to `round()`, keeping calm quotes competitive at `±1` tick while still widening/skewing during genuine toxicity spikes.
  *Note:* The final tuned config uses `min_half_spread_ticks=2` and `spread_floor_calm_ticks=2` (a 2-tick calm floor); a 1-tick calm experiment on seeds `4000..4019` lost PnL (`-1.92 ± 4.56`) because a 1-tick quote earns ~1 tick per fill against informed flow that moves 2–4 ticks.

### Bug 10: Markout EWMA deadlock permanently locked quotes behind Anchor after a toxic fill
- **What**: `ToxicityMonitor._evaluate_markouts` only updated `ewma_markout_ticks` when a matured fill was popped, with no time decay or markout clipping.
- **Symptom**: After a single `-5`-tick toxic fill, `adverse_selection_ticks` widened spreads past the 3-tick `AnchorLiquidityProvider`, dropping fills to zero and freezing `adverse_selection_ticks` high for the remainder of the episode.
- **Fix**: Added continuous exponential time decay (`tau = 8.0s`) and winsorized markout updates (`[-6, +6]` ticks, capped `adverse_selection_ticks <= 4.0`).

### Bug 11: Self-reinforcing `kappa` decay spiral when quoting wider than 1 tick
- **What**: `OrderArrivalIntensityEstimator` clamped `kappa_min = 60.0`, so fills at `>= 2` ticks (`1 / $0.02 = 50`) drove `kappa` down to `60.0`, inflating `(2/gamma)*ln(1 + gamma/kappa)` to `3.3` ticks total spread.
- **Symptom**: Wider quotes caused wider fill depths, lowering `kappa` and widening quotes further behind Anchor.
- **Fix**: Raised `kappa_min` to `150.0` so the A-S intensity term remains bounded (`<= 1.3` ticks total spread) while still adapting to arrival distance.

### Bug 12: Rejected `CancelIntent` leaked orphan resting orders, hitting `max_open_orders = 8`
- **What**: During rapid book-update bursts, `_sync_side` emitted `[CancelIntent, OrderIntent]` and cleared `_active_bid`/`_active_ask` before `RiskManager` evaluated the batch. When `max_message_rate_per_sec` rejected the `CancelIntent`, the old order remained resting on the exchange untracked.
- **Symptom**: Diagnostic inspection on seed `3000` revealed `5,050` risk violations (`3,105` `max_open_orders`, `1,780` `max_message_rate`), clogging all 8 open-order slots with stale orphan quotes and halving benign fill volume (`381` vs `716` lots).
- **Fix**: Added `on_cancel_rejected` callback from `SimulatorAdapter` to restore tracked quotes whenever a cancel is rejected by `RiskManager`, and added an `80ms` strategy-side pacer for routine repricing (while preserving zero-latency emergency pulls and fill reactions).








### Bug 13: Resilience pass altered strategy behavior on one-sided books
- **What**: The resilience pass moved the one-sided/empty-book guard in `AdaptiveASAgent.on_book_update` before updating `_last_snapshot`, `_last_book_time`, and `tox_mon.on_book_update(snapshot)`.
- **Symptom**: Seeds `4000..4054` gave `Adaptive A-S` mean PnL `+0.85` (`d0bc1b2`) vs `+0.97` (`1a6d69f`).
- **Diagnosis**: Ran each commit on macOS native and Docker, found bit-identical results per commit across platforms but different results between commits, then narrowed it with `git diff`.
- **Fix**: Kept the new ordering as intended safe degradation, documented it, and added a pinning test (`test_one_sided_and_empty_book_pin_no_quotes_and_no_state_update`).
