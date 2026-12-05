"""Disjoint-seed hyperparameter tuning for AdaptiveASAgent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.avellaneda_stoikov import AdaptiveASAgent
from src.agent.config import AgentConfig
from src.eval.runner import evaluate_agent_suite
from src.risk.config import RiskConfig
from src.sim.config import SimConfig

# Seed partitions:
# - TRAIN_SEEDS (1000..1019) and VAL_SEEDS (2000..2014): used for hyperparameter search
# - DEV_SEEDS (3000..3054): used during development (validation-grade, not clean test)
# - FRESH_TEST_SEEDS (4000..4054): clean fresh test range
TRAIN_SEEDS: list[int] = list(range(1000, 1020))
VAL_SEEDS: list[int] = list(range(2000, 2015))
DEV_SEEDS: list[int] = list(range(3000, 3055))
FRESH_TEST_SEEDS: list[int] = list(range(4000, 4055))

assert set(TRAIN_SEEDS).isdisjoint(VAL_SEEDS)
assert set(TRAIN_SEEDS).isdisjoint(DEV_SEEDS)
assert set(VAL_SEEDS).isdisjoint(DEV_SEEDS)
assert set(TRAIN_SEEDS).isdisjoint(FRESH_TEST_SEEDS)
assert set(VAL_SEEDS).isdisjoint(FRESH_TEST_SEEDS)
assert set(DEV_SEEDS).isdisjoint(FRESH_TEST_SEEDS)


def _score_aggregate(mean_sharpe: float, mean_pnl: float, mean_dd: float, mean_as: float) -> float:
    return mean_sharpe + 0.05 * mean_pnl - 0.12 * mean_dd - 0.05 * max(0.0, mean_as)


def tune_agent(
    sim_cfg: SimConfig,
    risk_cfg: RiskConfig,
    output_path: Path,
    n_trials: int = 24,
    search_seed: int = 777,
) -> tuple[AgentConfig, dict[str, Any]]:
    """Random search on TRAIN_SEEDS, top-K validation selection on VAL_SEEDS."""
    rng = np.random.default_rng(search_seed)
    base = AgentConfig(max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots)

    candidates: list[AgentConfig] = [base]
    for _ in range(max(1, n_trials - 1)):
        min_hs = int(rng.choice([1, 2]))
        candidates.append(
            base.model_copy(
                update={
                    "gamma_base": float(rng.uniform(0.14, 0.34)),
                    "effective_tau_sec": float(rng.uniform(2.5, 5.5)),
                    "base_order_size_lots": int(rng.choice([2, 3, 4])),
                    "min_half_spread_ticks": min_hs,
                    "spread_floor_calm_ticks": min_hs,
                    "tox_spread_mult": float(rng.uniform(0.6, 1.8)),
                    "as_feedback_gain": float(rng.uniform(0.4, 1.3)),
                    "tox_skew_ticks": float(rng.uniform(1.2, 3.0)),
                    "tox_pull_threshold": float(rng.uniform(0.78, 0.90)),
                    "jump_cooldown_sec": float(rng.uniform(0.12, 0.30)),
                    "reprice_threshold_ticks": 1,
                    "gamma_volatile_mult": float(rng.uniform(1.15, 1.50)),
                    "gamma_crisis_mult": float(rng.uniform(2.40, 3.60)),
                    "spread_floor_volatile_ticks": 2,
                    "spread_floor_crisis_ticks": int(rng.choice([4, 5, 6])),
                }
            )
        )

    train_scores: list[tuple[float, AgentConfig, float, float]] = []
    for cfg in candidates:
        agg, _, _ = evaluate_agent_suite(
            "train_cand",
            lambda c=cfg: AdaptiveASAgent("adaptive_as", c),
            sim_cfg,
            risk_cfg,
            TRAIN_SEEDS,
        )
        sc = _score_aggregate(agg.mean_sharpe, agg.mean_pnl, agg.mean_max_drawdown, agg.mean_adverse_selection)
        train_scores.append((sc, cfg, agg.mean_pnl, agg.mean_sharpe))

    train_scores.sort(key=lambda x: x[0], reverse=True)
    top_k = train_scores[: min(5, len(train_scores))]

    best_val_score = -1e18
    best_cfg = top_k[0][1]
    best_val_stats: dict[str, float] = {}

    for _, cfg, tr_pnl, tr_sharpe in top_k:
        val_agg, _, _ = evaluate_agent_suite(
            "val_cand",
            lambda c=cfg: AdaptiveASAgent("adaptive_as", c),
            sim_cfg,
            risk_cfg,
            VAL_SEEDS,
        )
        v_sc = _score_aggregate(
            val_agg.mean_sharpe,
            val_agg.mean_pnl,
            val_agg.mean_max_drawdown,
            val_agg.mean_adverse_selection,
        )
        if v_sc > best_val_score:
            best_val_score = v_sc
            best_cfg = cfg
            best_val_stats = {
                "train_pnl": tr_pnl,
                "train_sharpe": tr_sharpe,
                "val_pnl": val_agg.mean_pnl,
                "val_sharpe": val_agg.mean_sharpe,
                "val_max_drawdown": val_agg.mean_max_drawdown,
                "val_adverse_selection": val_agg.mean_adverse_selection,
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(best_cfg.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")

    summary = {
        "n_trials": len(candidates),
        "train_seeds": f"{TRAIN_SEEDS[0]}..{TRAIN_SEEDS[-1]} ({len(TRAIN_SEEDS)})",
        "val_seeds": f"{VAL_SEEDS[0]}..{VAL_SEEDS[-1]} ({len(VAL_SEEDS)})",
        "dev_seeds": f"{DEV_SEEDS[0]}..{DEV_SEEDS[-1]} ({len(DEV_SEEDS)})",
        "fresh_test_seeds": f"{FRESH_TEST_SEEDS[0]}..{FRESH_TEST_SEEDS[-1]} ({len(FRESH_TEST_SEEDS)})",
        "best_val_score": best_val_score,
        **best_val_stats,
    }
    return best_cfg, summary
