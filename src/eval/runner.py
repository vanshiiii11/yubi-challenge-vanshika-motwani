"""Evaluation harness, ablation runner, tournament engine, and stress suite."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from typing import Any, Callable

from src.agent.avellaneda_stoikov import AdaptiveASAgent
from src.agent.baselines import (
    AggressiveUndercutterAgent,
    InventorySkewAgent,
    LegacyV1Agent,
    NaiveFixedSpreadAgent,
)
from src.agent.config import AgentConfig
from src.eval.metrics import AggregateMetrics, EpisodeMetrics, aggregate_metrics, compute_episode_metrics
from src.interface.adapter import SimulatorAdapter
from src.interface.agent import MarketMakerAgent
from src.interface.types import AgentAccountState, Regime
from src.risk.config import RiskConfig
from src.risk.manager import RiskManager
from src.sim.config import SimConfig
from src.sim.engine import ExchangeSimulator


def build_adapter(
    agent: MarketMakerAgent,
    sim_cfg: SimConfig,
    risk_cfg: RiskConfig,
) -> SimulatorAdapter:
    """Wrap any ``MarketMakerAgent`` inside ``SimulatorAdapter`` with ``RiskManager``."""
    return SimulatorAdapter(
        agent=agent,
        risk_manager=RiskManager(risk_cfg, initial_ref_price=sim_cfg.fair_value.initial_price),
        account=AgentAccountState(trader_id=agent.agent_id),
        tick_size=sim_cfg.tick_size,
        lot_size=sim_cfg.lot_size,
    )


def compute_config_hash(sim_cfg: SimConfig, agent_cfg: AgentConfig, risk_cfg: RiskConfig) -> str:
    """Compute a deterministic short SHA-256 hash of all configs for reproducibility."""
    payload = json.dumps(
        {
            "sim": sim_cfg.model_dump(mode="json"),
            "agent": agent_cfg.model_dump(mode="json"),
            "risk": risk_cfg.model_dump(mode="json"),
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def environment_metadata(
    sim_cfg: SimConfig,
    agent_cfg: AgentConfig,
    risk_cfg: RiskConfig,
    seed_summary: str,
) -> dict[str, Any]:
    """Capture host environment, Python version, seeds, and config hash."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "seeds": seed_summary,
        "config_hash": compute_config_hash(sim_cfg, agent_cfg, risk_cfg),
    }


def evaluate_agent_suite(
    label: str,
    agent_factory: Callable[[], MarketMakerAgent],
    sim_cfg: SimConfig,
    risk_cfg: RiskConfig,
    seeds: list[int],
    markout_horizon_sec: float = 1.5,
) -> tuple[AggregateMetrics, list[EpisodeMetrics], float]:
    """Evaluate a single-agent factory across ``seeds`` and return (agg, episodes, events_per_sec)."""
    sim = ExchangeSimulator(sim_cfg)
    episodes: list[EpisodeMetrics] = []
    total_events = 0
    total_wall = 0.0

    for seed in seeds:
        agent = agent_factory()
        adapter = build_adapter(agent, sim_cfg, risk_cfg)
        res = sim.run(seed=seed, adapters=[adapter])
        total_events += res.total_events
        total_wall += res.wall_time_sec
        episodes.append(
            compute_episode_metrics(
                res,
                agent.agent_id,
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
                markout_horizon_sec=markout_horizon_sec,
            )
        )

    throughput = total_events / max(1e-9, total_wall)
    return aggregate_metrics(label, episodes), episodes, throughput


def run_regime_breakdown(
    agent_factory: Callable[[], MarketMakerAgent],
    sim_cfg: SimConfig,
    risk_cfg: RiskConfig,
    seeds: list[int],
) -> dict[str, AggregateMetrics]:
    """Evaluate agent separately under Calm, Volatile, Crisis, and Toxic-Heavy workloads."""
    results: dict[str, AggregateMetrics] = {}
    for regime in (Regime.CALM, Regime.VOLATILE, Regime.CRISIS):
        r_cfg = sim_cfg.model_copy(
            update={"fair_value": sim_cfg.fair_value.model_copy(update={"forced_regime": regime})}
        )
        agg, _, _ = evaluate_agent_suite(f"regime_{regime.value}", agent_factory, r_cfg, risk_cfg, seeds)
        results[regime.value] = agg

    toxic_cfg = sim_cfg.model_copy(
        update={
            "toxic_multiplier": 3.0,
            "informed_rate_multiplier": 1.6,
            "fair_value": sim_cfg.fair_value.model_copy(update={"forced_regime": Regime.VOLATILE}),
        }
    )
    agg_tox, _, _ = evaluate_agent_suite("regime_toxic_heavy", agent_factory, toxic_cfg, risk_cfg, seeds)
    results["toxic_heavy"] = agg_tox
    return results


def run_ablations(
    agent_cfg: AgentConfig,
    sim_cfg: SimConfig,
    risk_cfg: RiskConfig,
    seeds: list[int],
) -> list[AggregateMetrics]:
    """Run controlled ablations on identical seeds: Naive, A-S (no toxicity), Full Adaptive A-S."""
    naive_agg, _, _ = evaluate_agent_suite(
        "Naive Fixed Spread",
        lambda: NaiveFixedSpreadAgent(
            "naive_fixed",
            half_spread_ticks=2,
            order_size_lots=agent_cfg.base_order_size_lots,
            max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
        ),
        sim_cfg,
        risk_cfg,
        seeds,
    )

    no_tox_cfg = agent_cfg.model_copy(
        update={
            "enable_toxicity": False,
            "enable_as_feedback": False,
            "enable_anti_gaming": False,
            "enable_regime": False,
        }
    )
    no_tox_agg, _, _ = evaluate_agent_suite(
        "A-S (No Toxicity/Regime)",
        lambda: AdaptiveASAgent("as_no_tox", no_tox_cfg),
        sim_cfg,
        risk_cfg,
        seeds,
    )

    full_agg, _, _ = evaluate_agent_suite(
        "Adaptive A-S (Full)",
        lambda: AdaptiveASAgent("adaptive_as", agent_cfg),
        sim_cfg,
        risk_cfg,
        seeds,
    )
    return [naive_agg, no_tox_agg, full_agg]


def run_tournament(
    agent_cfg: AgentConfig,
    sim_cfg: SimConfig,
    risk_cfg: RiskConfig,
    seeds: list[int],
) -> tuple[list[AggregateMetrics], list[tuple[str, AggregateMetrics, AggregateMetrics]], float]:
    """Run multi-agent shared-book tournament + head-to-head matches vs each opponent."""
    sim = ExchangeSimulator(sim_cfg)

    def make_roster() -> list[MarketMakerAgent]:
        return [
            AdaptiveASAgent("adaptive_as", agent_cfg),
            LegacyV1Agent(
                "legacy_v1",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
            AggressiveUndercutterAgent(
                "aggressive_undercutter",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
            InventorySkewAgent(
                "inv_skew",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
            NaiveFixedSpreadAgent(
                "naive_fixed",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
        ]

    # Multi-agent shared-book tournament (all 5 MMs competing simultaneously)
    by_agent: dict[str, list[EpisodeMetrics]] = {}
    total_events = 0
    total_wall = 0.0

    for seed in seeds:
        roster = make_roster()
        adapters = [build_adapter(a, sim_cfg, risk_cfg) for a in roster]
        res = sim.run(seed=seed, adapters=adapters)
        total_events += res.total_events
        total_wall += res.wall_time_sec
        for a in roster:
            m = compute_episode_metrics(
                res,
                a.agent_id,
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
                markout_horizon_sec=agent_cfg.markout_horizon_sec,
            )
            by_agent.setdefault(a.agent_id, []).append(m)

    leaderboard = [aggregate_metrics(aid, eps) for aid, eps in by_agent.items()]
    leaderboard.sort(key=lambda x: (x.mean_pnl, x.mean_sharpe), reverse=True)

    # Head-to-head pairings: AdaptiveAS vs each opponent
    h2h_seeds = seeds[: min(len(seeds), 10)]
    h2h_results: list[tuple[str, AggregateMetrics, AggregateMetrics]] = []
    opponent_builders: list[tuple[str, Callable[[], MarketMakerAgent]]] = [
        (
            "legacy_v1",
            lambda: LegacyV1Agent(
                "legacy_v1",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
        ),
        (
            "aggressive_undercutter",
            lambda: AggressiveUndercutterAgent(
                "aggressive_undercutter",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
        ),
        (
            "inv_skew",
            lambda: InventorySkewAgent(
                "inv_skew",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
        ),
        (
            "naive_fixed",
            lambda: NaiveFixedSpreadAgent(
                "naive_fixed",
                order_size_lots=max(1, agent_cfg.base_order_size_lots - 1),
                max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots,
            ),
        ),
    ]

    for opp_name, opp_fn in opponent_builders:
        hero_eps: list[EpisodeMetrics] = []
        opp_eps: list[EpisodeMetrics] = []
        for seed in h2h_seeds:
            hero = AdaptiveASAgent("adaptive_as", agent_cfg)
            opp = opp_fn()
            res = sim.run(
                seed=seed,
                adapters=[build_adapter(hero, sim_cfg, risk_cfg), build_adapter(opp, sim_cfg, risk_cfg)],
            )
            total_events += res.total_events
            total_wall += res.wall_time_sec
            hero_eps.append(compute_episode_metrics(res, "adaptive_as", risk_cfg.max_abs_inventory_lots))
            opp_eps.append(compute_episode_metrics(res, opp_name, risk_cfg.max_abs_inventory_lots))
        h2h_results.append(
            (
                opp_name,
                aggregate_metrics("adaptive_as", hero_eps),
                aggregate_metrics(opp_name, opp_eps),
            )
        )

    throughput = total_events / max(1e-9, total_wall)
    return leaderboard, h2h_results, throughput


def run_stress_suite(
    agent_cfg: AgentConfig,
    sim_cfg: SimConfig,
    risk_cfg: RiskConfig,
    seeds: list[int],
) -> list[tuple[str, AggregateMetrics, AggregateMetrics]]:
    """Evaluate AdaptiveAS vs LegacyV1 under harsh modified-parameter stress scenarios."""
    scenarios: list[tuple[str, SimConfig]] = [
        ("High Vol (2.2x)", sim_cfg.model_copy(update={"vol_multiplier": 2.2})),
        ("High Informed (2.5x)", sim_cfg.model_copy(update={"informed_rate_multiplier": 2.5})),
        (
            "High Latency (40ms/20ms)",
            sim_cfg.model_copy(
                update={
                    "latency": sim_cfg.latency.model_copy(
                        update={"agent_latency_sec": 0.040, "feed_latency_sec": 0.020}
                    )
                }
            ),
        ),
        (
            "Crisis + 3x Toxic",
            sim_cfg.model_copy(
                update={
                    "toxic_multiplier": 3.0,
                    "fair_value": sim_cfg.fair_value.model_copy(update={"forced_regime": Regime.CRISIS}),
                }
            ),
        ),
    ]

    out: list[tuple[str, AggregateMetrics, AggregateMetrics]] = []
    for name, s_cfg in scenarios:
        hero_agg, _, _ = evaluate_agent_suite(
            f"{name} [AdaptiveAS]",
            lambda: AdaptiveASAgent("adaptive_as", agent_cfg),
            s_cfg,
            risk_cfg,
            seeds,
        )
        leg_agg, _, _ = evaluate_agent_suite(
            f"{name} [LegacyV1]",
            lambda: LegacyV1Agent("legacy_v1", max_abs_inventory_lots=risk_cfg.max_abs_inventory_lots),
            s_cfg,
            risk_cfg,
            seeds,
        )
        out.append((name, hero_agg, leg_agg))
    return out


def format_leaderboard_table(rows: list[AggregateMetrics], title: str) -> str:
    """Format an ASCII leaderboard table suitable for CLI output and reports."""
    header = (
        f"\n=== {title} ===\n"
        f"{'Rank':<4} {'Agent / Variant':<25} {'PnL (Mean±Std)':>18} {'Sharpe':>8} "
        f"{'MaxDD':>8} {'SpreadCap':>10} {'AdvSel':>9} {'InvPnL':>9} {'Lat p99(us)':>12}"
    )
    sep = "-" * len(header.splitlines()[-1])
    lines = [header, sep]
    for rank, r in enumerate(rows, start=1):
        pnl_str = f"{r.mean_pnl:+7.2f}±{r.std_pnl:5.2f}"
        lines.append(
            f"{rank:<4} {r.label:<25} {pnl_str:>18} {r.mean_sharpe:>8.2f} "
            f"{r.mean_max_drawdown:>8.2f} {r.mean_spread_capture:>10.2f} "
            f"{r.mean_adverse_selection:>9.2f} {r.mean_inventory_pnl:>+9.2f} {r.p99_latency_us:>12.1f}"
        )
    return "\n".join(lines)
