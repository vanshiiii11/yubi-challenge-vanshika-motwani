"""Evaluation and tournament suite."""

from src.eval.metrics import AggregateMetrics, EpisodeMetrics, aggregate_metrics, compute_episode_metrics
from src.eval.runner import (
    build_adapter,
    compute_config_hash,
    environment_metadata,
    evaluate_agent_suite,
    format_leaderboard_table,
    run_ablations,
    run_regime_breakdown,
    run_stress_suite,
    run_tournament,
)

__all__ = [
    "AggregateMetrics",
    "EpisodeMetrics",
    "aggregate_metrics",
    "build_adapter",
    "compute_config_hash",
    "compute_episode_metrics",
    "environment_metadata",
    "evaluate_agent_suite",
    "format_leaderboard_table",
    "run_ablations",
    "run_regime_breakdown",
    "run_stress_suite",
    "run_tournament",
]
