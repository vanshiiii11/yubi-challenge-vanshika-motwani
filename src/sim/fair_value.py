"""Regime-switching GBM + jump + stochastic-volatility latent fair-value process."""

from __future__ import annotations

import math

import numpy as np

from src.interface.types import Regime
from src.sim.config import FairValueConfig, RegimeParams

_REGIME_ORDER = (Regime.CALM, Regime.VOLATILE, Regime.CRISIS)


class FairValueProcess:
    """Pre-generated deterministic latent fair-value and regime trajectory.

    Using a fixed fine time grid ``dt_sec`` allows O(1) lookups of both current
    fair value ``V(t)`` and future fair value ``V(t + horizon)`` (for informed
    traders) without breaking determinism across agent configurations.
    """

    def __init__(
        self,
        config: FairValueConfig,
        total_duration_sec: float,
        rng: np.random.Generator,
        vol_multiplier: float = 1.0,
    ) -> None:
        self.config = config
        self.dt_sec = config.dt_sec
        self.vol_multiplier = vol_multiplier

        n_steps = int(math.ceil(total_duration_sec / self.dt_sec)) + 2
        self._prices = np.empty(n_steps, dtype=np.float64)
        self._vols = np.empty(n_steps, dtype=np.float64)
        self._regimes: list[Regime] = []

        if config.forced_regime is not None:
            regime = config.forced_regime
        elif config.initial_regime is not None:
            regime = config.initial_regime
        else:
            regime = _REGIME_ORDER[int(rng.choice(3, p=[0.60, 0.30, 0.10]))]

        stay_prob_step = config.regime_stay_prob_per_sec ** self.dt_sec
        sqrt_dt = math.sqrt(self.dt_sec)

        price = config.initial_price
        log_vol_state = 0.0  # zero-mean OU stochastic-volatility multiplier
        ou_kappa = 0.5
        ou_sigma = 0.25

        for idx in range(n_steps):
            self._prices[idx] = price
            self._regimes.append(regime)

            rp: RegimeParams = config.params_for(regime)
            # Stochastic vol fluctuation around regime baseline
            log_vol_state += -ou_kappa * log_vol_state * self.dt_sec + ou_sigma * sqrt_dt * float(
                rng.standard_normal()
            )
            log_vol_state = max(-0.6, min(0.6, log_vol_state))
            sigma = rp.vol_per_sqrt_sec * self.vol_multiplier * math.exp(log_vol_state)
            self._vols[idx] = sigma

            # GBM diffusion
            z = float(rng.standard_normal())
            log_ret = (config.drift_per_sec - 0.5 * sigma * sigma) * self.dt_sec + sigma * sqrt_dt * z

            # Poisson jumps
            n_jumps = int(rng.poisson(rp.jump_rate_per_sec * self.dt_sec))
            if n_jumps > 0:
                jump_std = rp.jump_std_bps * 1e-4
                log_ret += float(np.sum(rng.normal(0.0, jump_std, size=n_jumps)))

            price = max(1.0, price * math.exp(log_ret))

            # Markov regime transition
            if config.forced_regime is None and float(rng.random()) > stay_prob_step:
                if regime is Regime.CALM:
                    regime = Regime.VOLATILE
                elif regime is Regime.VOLATILE:
                    regime = Regime.CALM if float(rng.random()) < 0.72 else Regime.CRISIS
                else:
                    regime = Regime.VOLATILE if float(rng.random()) < 0.85 else Regime.CALM

    def _index(self, t: float) -> int:
        if t <= 0.0:
            return 0
        idx = int(t / self.dt_sec)
        if idx >= len(self._prices):
            return len(self._prices) - 1
        return idx

    def fair_at(self, t: float) -> float:
        """Return interpolated latent fair value at time ``t``."""
        if t <= 0.0:
            return float(self._prices[0])
        pos = t / self.dt_sec
        idx = int(pos)
        if idx >= len(self._prices) - 1:
            return float(self._prices[-1])
        frac = pos - idx
        return float(self._prices[idx] * (1.0 - frac) + self._prices[idx + 1] * frac)

    def regime_at(self, t: float) -> Regime:
        """Return latent regime at time ``t``."""
        return self._regimes[self._index(t)]

    def vol_at(self, t: float) -> float:
        """Return instantaneous latent volatility (per sqrt(sec)) at time ``t``."""
        return float(self._vols[self._index(t)])

    def regime_counts(self, duration_sec: float) -> dict[Regime, int]:
        """Count steps spent in each regime within ``[0, duration_sec]``."""
        end_idx = min(len(self._regimes), int(math.ceil(duration_sec / self.dt_sec)) + 1)
        counts = {Regime.CALM: 0, Regime.VOLATILE: 0, Regime.CRISIS: 0}
        for r in self._regimes[:end_idx]:
            counts[r] += 1
        return counts

    def dominant_regime(self, duration_sec: float) -> Regime:
        """Return the regime with the plurality of steps during the episode."""
        counts = self.regime_counts(duration_sec)
        return max(counts, key=lambda r: counts[r])
